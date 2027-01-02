# frozen_string_literal: true

# Issue #475: combined n-best decoding + sentence accept gate for the en
# GECToR tagger (grammar-en v0.5.0-deberta-real-mix).
#
# Runs the gem's n-best decode (GectorDecoder#correct_nbest semantics:
# greedy ROUNDS trace plus single-decision edit variants and earlier
# round snapshots) and records, for every candidate, the applied-edit
# trace the sentence accept head consumes (round, index, label,
# confidence, keep/second confidence, before/after tokens). This lets
# the Python evaluator score the accept head on the *selected*
# candidate's edit set, not only on the greedy trace.
#
# Usage:
#   ruby -I<gem lib> -rkotoshu scripts/en_stack_decode.rb \
#     MODEL_DIR IN.txt OUT.jsonl [SHARD_INDEX SHARD_COUNT]
#
# ENV: MODE=nbest|baseline (nbest default; baseline records the gem
#        GectorDecoder#correct single-pass decode only, for latency)
#      ROUNDS (4), MIN_CONFIDENCE (0.3, the shipped serving calibration),
#      TOP_K (3), GRAY_FLOOR (0.05), MAX_PROMOTE (2),
#      ORT_THREADS (unset: onnxruntime default),
#      WARMUP=1 runs one untimed decode before the loop.

require "json"

module EnStackDecode
  # Mirror of Kotoshu::Grammar::GectorDecoder's private decode helpers
  # with applied-edit recording. Tokens/labels/deltas match the gem.
  class Decoder
    def initialize(tagger:, rounds:, min_confidence:, top_k: 3,
                   gray_floor: 0.05, max_promote: 2)
      @tagger = tagger
      @rounds = rounds
      @min_confidence = min_confidence
      @top_k = top_k
      @gray_floor = gray_floor
      @max_promote = max_promote
    end

    def correct(words)
      Kotoshu::Grammar::GectorDecoder.new(
        tagger: @tagger, rounds: @rounds, min_confidence: @min_confidence,
        accept_head: false
      ).correct(words)
    end

    def nbest(words)
      trace, snapshots = trace_rounds(words)
      builder = CandidateSet.new
      baseline_applied = trace.flat_map do |rd|
        rd[:fired].map { |f| record_from_finding(rd[:round], f) }
      end
      builder.add("baseline", snapshots.last, 0.0, [], baseline_applied,
                  { rounds: trace.length })
      add_round_stops(builder, trace, snapshots)
      add_edit_flips(builder, words, trace)
      add_promotions(builder, words, trace)
      { baseline: snapshots.last, candidates: builder.entries,
        rounds_executed: trace.length }
    end

    private

    # Deduplicated candidate list keyed by the token sequence.
    class CandidateSet
      def initialize
        @entries = []
        @seen = {}
      end

      attr_reader :entries

      def add(kind, tokens, delta_channel, changes, applied, extra = {})
        key = tokens.join("\u0000")
        return if @seen.key?(key)

        @seen[key] = true
        @entries << { kind: kind.to_s, tokens: tokens,
                      delta_channel: delta_channel.round(6),
                      changes: changes, applied: applied }.merge(extra)
      end
    end

    # Greedy round loop identical to GectorDecoder#trace_rounds, with
    # per-finding before/after tokens and accept-head decision fields.
    def trace_rounds(words)
      tokens = words.dup
      trace = []
      snapshots = [words.dup]
      @rounds.times do |round|
        dists = @tagger.label_distributions(tokens, top_k: @top_k)
        findings = dists.filter_map do |d|
          best = d[:top].first
          next if best.nil? || d[:keep_confidence] >= best[:confidence]

          second = d[:top][1]
          second_conf = [d[:keep_confidence],
                         second ? second[:confidence] : 0.0].max
          { index: d[:index], label: best[:label],
            confidence: best[:confidence].round(4),
            keep_confidence: d[:keep_confidence].round(4),
            second_confidence: second_conf.round(4),
            dist: d }
        end
        gated = apply_order(findings.select do |f|
          f[:confidence] >= @min_confidence && f[:index] < tokens.length
        end)
        before = tokens.dup
        fired = []
        gated.each do |f|
          before_token = tokens[f[:index]]
          result = apply(f[:label], tokens, f[:index])
          next if result.nil?

          tokens = result
          fired << f.merge(before: before_token,
                           after: extract_after(f[:label], before_token))
        end
        trace << { round: round, before: before, fired: fired,
                   dists: dists, after: tokens.dup }
        snapshots << tokens.dup
        break if fired.empty?
      end
      [trace, snapshots]
    end

    def record_from_finding(round, f, label: f[:label], confidence: nil,
                            second_confidence: nil)
      { round: round + 1, index: f[:index], label: label,
        confidence: (confidence || f[:confidence]).to_f,
        keep_confidence: f[:keep_confidence].to_f,
        second_confidence: (second_confidence || f[:second_confidence]).to_f,
        before: f[:before].to_s, after: f[:after] }
    end

    def add_round_stops(builder, trace, snapshots)
      trace.each_index do |stop|
        delta = 0.0
        changes = []
        trace[stop..].each do |rd|
          rd[:fired].each do |f|
            delta += log_prob(1.0 - f[:confidence]) - log_prob(f[:confidence])
            changes << change_entry(rd[:round], f[:index], f[:label], "$KEEP",
                                    f[:confidence], 1.0 - f[:confidence])
          end
        end
        applied = trace[0...stop].flat_map do |rd|
          rd[:fired].map { |f| record_from_finding(rd[:round], f) }
        end
        builder.add("round_stop", snapshots[stop], delta, changes, applied,
                    { rounds: stop })
      end
    end

    def add_edit_flips(builder, words, trace)
      trace.each do |rd|
        rd[:fired].each_with_index do |f, slot|
          delta = log_prob(1.0 - f[:confidence]) - log_prob(f[:confidence])
          tokens, applied = replay_rounds(words, trace,
                                          { [rd[:round], slot] => :keep })
          builder.add("flip_keep", tokens, delta,
                      [change_entry(rd[:round], f[:index], f[:label], "$KEEP",
                                    f[:confidence], 1.0 - f[:confidence])],
                      applied)
          dist = rd[:dists].find { |d| d[:index] == f[:index] }
          next if dist.nil?

          alternatives = dist[:top].reject do |t|
            t[:label] == f[:label] || t[:confidence] <= 0.0
          end.first(@top_k - 1)
          alternatives.each do |alt|
            delta = log_prob(alt[:confidence]) - log_prob(f[:confidence])
            second_conf = [f[:confidence],
                           dist[:keep_confidence]].max.round(4)
            mod = { label: alt[:label],
                    confidence: alt[:confidence].round(4),
                    second_confidence: second_conf }
            tokens, applied = replay_rounds(
              words, trace, { [rd[:round], slot] => mod }
            )
            builder.add("flip_label", tokens, delta,
                        [change_entry(rd[:round], f[:index], f[:label],
                                      alt[:label], f[:confidence],
                                      alt[:confidence])],
                        applied)
          end
        end
      end
    end

    def add_promotions(builder, words, trace)
      trace.each do |rd|
        fired = rd[:fired].map { |f| f[:index] }
        promoted = rd[:dists].filter_map do |d|
          next if fired.include?(d[:index])

          best = d[:top].first
          next if best.nil? || best[:confidence] < @gray_floor ||
            best[:confidence] <= 0.0

          [best[:confidence], d[:index], best[:label], d]
        end
        promoted.sort_by { |confidence, index, _, _| [-confidence, index] }
          .first(@max_promote).each do |confidence, index, label, d|
          second = d[:top][1]
          second_conf = [d[:keep_confidence],
                         second ? second[:confidence] : 0.0].max.round(4)
          addition = { index: index, label: label,
                       confidence: confidence.round(4),
                       keep_confidence: d[:keep_confidence].round(4),
                       second_confidence: second_conf }
          tokens, applied = replay_rounds(words, trace, {},
                                          { rd[:round] => [addition] })
          builder.add("promote", tokens, log_prob(confidence),
                      [change_entry(rd[:round], index, "$KEEP", label,
                                    1.0, confidence)], applied)
        end
      end
    end

    # Re-apply recorded round decisions onto a variant, capturing the
    # applied-edit trace of the resulting candidate.
    def replay_rounds(words, trace, mods = {}, additions = {})
      tokens = words.dup
      applied = []
      trace.each do |rd|
        map = align_tokens(rd[:before], tokens)
        actions = []
        rd[:fired].each_with_index do |f, slot|
          mod = mods[[rd[:round], slot]]
          next if mod == :keep

          actions << { orig_index: f[:index],
                       label: mod.is_a?(Hash) ? mod[:label] : (mod || f[:label]),
                       base: f, mod: mod.is_a?(Hash) ? mod : nil }
        end
        (additions[rd[:round]] || []).each do |a|
          actions << { orig_index: a[:index], label: a[:label],
                       base: nil, mod: a }
        end
        resolved = actions.filter_map do |a|
          idx = map[a[:orig_index]]
          next if idx.nil? || idx >= tokens.length

          a.merge(index: idx)
        end
        apply_order(resolved).each do |a|
          before_token = tokens[a[:index]]
          result = apply(a[:label], tokens, a[:index])
          next if result.nil?

          tokens = result
          conf, keep, second = decision_stats(a)
          applied << { round: rd[:round] + 1, index: a[:index],
                       label: a[:label], confidence: conf,
                       keep_confidence: keep, second_confidence: second,
                       before: before_token,
                       after: extract_after(a[:label], before_token) }
        end
      end
      [tokens, applied]
    end

    def decision_stats(a)
      if a[:base].nil? # promotion
        [a[:mod][:confidence].to_f, a[:mod][:keep_confidence].to_f,
         a[:mod][:second_confidence].to_f]
      elsif a[:mod] # flip_label
        [a[:mod][:confidence].to_f, a[:base][:keep_confidence].to_f,
         a[:mod][:second_confidence].to_f]
      else # unchanged replayed decision
        [a[:base][:confidence].to_f, a[:base][:keep_confidence].to_f,
         a[:base][:second_confidence].to_f]
      end
    end

    # Gem GectorDecoder#apply_order (v1.0.24): right-to-left, dropping the
    # $DELETE a $MERGE_x on its left consumes (commit 3e17e89).
    def apply_order(gated)
      merging = {}
      gated.each do |f|
        merging[f[:index]] = true if f[:label].to_s.start_with?("$MERGE_")
      end
      gated.reject do |f|
        f[:label] == "$DELETE" && f[:index].positive? && merging[f[:index] - 1]
      end.sort_by { |f| -f[:index] }
    end

    # Longest-common-subsequence mapping (same as GectorDecoder).
    def align_tokens(orig, cur)
      n = orig.length
      m = cur.length
      dp = Array.new(n + 1) { Array.new(m + 1, 0) }
      (n - 1).downto(0) do |i|
        (m - 1).downto(0) do |j|
          dp[i][j] = if orig[i] == cur[j]
                       dp[i + 1][j + 1] + 1
                     else
                       [dp[i + 1][j], dp[i][j + 1]].max
                     end
        end
      end
      map = Array.new(n)
      i = 0
      j = 0
      while i < n && j < m
        if orig[i] == cur[j]
          map[i] = j
          i += 1
          j += 1
        elsif dp[i + 1][j] >= dp[i][j + 1]
          i += 1
        else
          j += 1
        end
      end
      map
    end

    def log_prob(value)
      Math.log(value.clamp(1e-9, 1.0))
    end

    def change_entry(round, index, from, to, from_prob, to_prob)
      { round: round, index: index, from: from, to: to,
        p_from: from_prob.round(6), p_to: to_prob.round(6) }
    end

    def extract_after(label, before_token)
      case label
      when /\A\$REPLACE_(.+)\z/, /\A\$APPEND_(.+)\z/, /\A\$MERGE_(.+)\z/
        Regexp.last_match(1).split
      when "$DELETE" then []
      when "$TRANSFORM_VERB_S" then [Kotoshu::Grammar::Morphology.inflect_3sg(before_token)]
      when "$TRANSFORM_VERB_ED" then [inflect_past(before_token)]
      when "$TRANSFORM_VERB_ING" then [inflect_ing(before_token)]
      when "$TRANSFORM_VERB_BASE" then [Kotoshu::Grammar::Morphology.uninflect_3sg(before_token)]
      when "$TRANSFORM_CASE_CAPITALIZE" then [before_token.capitalize]
      when "$TRANSFORM_CASE_LOWER" then [before_token.downcase]
      else []
      end
    end

    def apply(label, tokens, index)
      case label
      when /\A\$REPLACE_(.+)\z/ then tokens.dup.tap { |t| t[index] = Regexp.last_match(1) }
      when /\A\$APPEND_(.+)\z/
        out = tokens.dup
        out.insert(index + 1, *Regexp.last_match(1).split)
        out
      when "$DELETE" then tokens.dup.tap { |t| t.delete_at(index) }
      when "$TRANSFORM_VERB_S" then tokens.dup.tap { |t| t[index] = Kotoshu::Grammar::Morphology.inflect_3sg(t[index]) }
      when "$TRANSFORM_VERB_ED"
        tokens.dup.tap { |t| t[index] = inflect_past(t[index]) }
      when "$TRANSFORM_VERB_ING"
        tokens.dup.tap { |t| t[index] = inflect_ing(t[index]) }
      when "$TRANSFORM_VERB_BASE" then tokens.dup.tap { |t| t[index] = Kotoshu::Grammar::Morphology.uninflect_3sg(t[index]) }
      when "$TRANSFORM_CASE_CAPITALIZE" then tokens.dup.tap { |t| t[index] = t[index].capitalize }
      when "$TRANSFORM_CASE_LOWER" then tokens.dup.tap { |t| t[index] = t[index].downcase }
      when /\A\$MERGE_(.+)\z/
        return nil if index + 1 >= tokens.length

        out = tokens.dup
        out[index] = Regexp.last_match(1)
        out.delete_at(index + 1)
        out
      end
    end

    def inflect_past(word)
      base = word.downcase
      ["d", "ed"].each do |suffix|
        stem = base[0...-suffix.length]
        if base.end_with?(suffix) && !stem.empty?
          irregular = Kotoshu::Grammar::Morphology::PAST_OF[base]
          return irregular if irregular
        end
      end
      if base.end_with?("e") then "#{base}d"
      elsif base.match?(/[^aeiou]y\z/) then "#{base[0..-2]}ied"
      else "#{base}ed"
      end
    end

    def inflect_ing(word)
      base = word.downcase
      return "#{base[0..-2]}ing" if base.end_with?("e") && !base.end_with?("ee")
      return "#{base}#{base[-1]}ing" if base.match?(/[aeiou][bcdfgklmnprstvz]\z/) && base.length <= 4

      "#{base}ing"
    end
  end
end

if $PROGRAM_NAME == __FILE__
  require "kotoshu"

  model_dir, input, output = ARGV[0], ARGV[1], ARGV[2]
  abort "usage: en_stack_decode.rb MODEL_DIR IN OUT [SHARD_INDEX SHARD_COUNT]" unless
    model_dir && input && output
  shard_index = (ARGV[3] || "0").to_i
  shard_count = (ARGV[4] || "1").to_i

  mode = ENV.fetch("MODE", "nbest")
  rounds = (ENV["ROUNDS"] || "4").to_i
  min_confidence = ENV.fetch("MIN_CONFIDENCE", "0.3").to_f
  top_k = ENV.fetch("TOP_K", "3").to_i
  gray_floor = ENV.fetch("GRAY_FLOOR", "0.05").to_f
  max_promote = ENV.fetch("MAX_PROMOTE", "2").to_i
  session_options = {}
  if ENV["ORT_THREADS"]
    session_options = { intra_op_num_threads: ENV["ORT_THREADS"].to_i,
                        inter_op_num_threads: 1 }
  end

  tagger = Kotoshu::Grammar::Tagger.from_dir(model_dir,
                                             session_options: session_options)
  decoder = EnStackDecode::Decoder.new(tagger: tagger, rounds: rounds,
                                       min_confidence: min_confidence,
                                       top_k: top_k, gray_floor: gray_floor,
                                       max_promote: max_promote)

  if ENV["WARMUP"] == "1"
    first = File.foreach(input).first
    unless first.nil?
      words = first.chomp.split
      if mode == "baseline"
        decoder.correct(words)
      else
        decoder.nbest(words)
      end
    end
  end

  started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  File.open(output, "w") do |out|
    File.foreach(input).with_index do |line, index|
      next unless index % shard_count == shard_index

      words = line.chomp.split
      t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      if mode == "baseline"
        corrected = decoder.correct(words)[:corrected]
        elapsed = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0) * 1000.0
        out.puts JSON.generate({ id: index, source: words,
                                 baseline: corrected,
                                 decode_ms: elapsed.round(2) })
      else
        result = decoder.nbest(words)
        elapsed = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0) * 1000.0
        out.puts JSON.generate({
                                 id: index, source: words,
                                 baseline: result[:baseline],
                                 candidates: result[:candidates],
                                 rounds_executed: result[:rounds_executed],
                                 decode_ms: elapsed.round(2)
                               })
      end
      out.flush
    end
  end
  warn "shard #{shard_index}/#{shard_count} (#{mode}): " \
       "#{(Process.clock_gettime(Process::CLOCK_MONOTONIC) - started).round(1)}s"
end
