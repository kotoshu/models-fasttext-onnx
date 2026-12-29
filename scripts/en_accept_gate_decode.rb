# frozen_string_literal: true

# Issue #459: sentence-level edit-acceptance gate for the en GECToR
# tagger (grammar-en v0.5.0-deberta-real-mix).
#
# Decodes a sentence-per-line file with the shipped ONNX artifact and
# records a per-sentence trace: every applied edit (round, index,
# label, confidence, keep-confidence, before/after text) plus the
# sentence-level feature vector the accept head consumes. The decode
# loop is byte-for-byte the gem's Kotoshu::Grammar::GectorDecoder
# semantics (rounds, threshold, right-to-left apply, morphology), so
# the unchanged decode reproduces the published CoNLL-14 gate.
#
# An optional accept-head model (JSON, exported by
# scripts/en_accept_gate_train.py) scores each sentence; when its
# accept probability is below --accept-threshold the sentence's whole
# edit set is rejected and the source sentence is emitted instead.
#
# Usage:
#   ruby -I<gem lib> -rkotoshu scripts/en_accept_gate_decode.rb \
#     MODEL_DIR IN.txt OUT.txt \
#     [--trace TRACE.jsonl] [--rounds 4] [--min-confidence 0.0] \
#     [--threads 1] [--freq FREQ.json] \
#     [--gate GATE.json] [--accept-threshold 0.5]
#
#   --threads (or ORT_THREADS) sets onnxruntime intra-op threads; the
#   serving default 1 thread lets N parallel worker processes fill an
#   8-vCPU box without oversubscription.
#
#   FREQ.json is the unigram log-frequency table baked alongside the
#   head ({"word": log10(count+1), ...}, lowercase keys).
#
#   GATE.json formats:
#     {"format":"linear","features":[...],"weights":[...],
#      "means":[...],"scales":[...],"intercept":b}
#     (score = b + sum w_i * (x_i - mean_i) / scale_i, sigmoid -> p)
#     {"format":"gbdt","features":[...],"init":b0,"learning_rate":lr,
#      "trees":[{"feature":[...],"threshold":[...],"left":[...],
#                "right":[...],"value":[...]}]}
#     (score = b0 + lr * sum tree predict, sigmoid -> p)

require "json"

module EnAcceptGate
  CLOSED_WORDS = %w[
    a an the is are was were be been being am has have had do does did
    this that these those in on at to of for with by from and or but not
    no so as if than then there their they're its it's your you're his
    her him he she it we they i you me my our us them who whom whose which
    what when where why how will would can could should may might must
    shall
  ].to_h { |w| [w, true] }.freeze

  # Feature names in canonical order (training and serving share this
  # list; the Python trainer asserts the same ordering).
  FEATURES = %w[
    n_edits log_n_edits n_rounds max_round frac_round1
    min_conf mean_conf max_conf sum_log_conf mean_log_conf
    min_keep_conf mean_keep_conf max_keep_conf sum_log_keep
    min_margin mean_margin max_margin sum_log_margin_ratio
    n_replace n_append n_delete n_transform_case n_transform_verb n_merge
    n_punct_edit n_closed_edit n_open_replace n_word_append n_punct_append
    n_conf_lt_03 n_conf_lt_05 n_conf_lt_07
    n_tokens edit_density unk_rate_source
    mean_freq_before min_freq_before mean_freq_after min_freq_after
    mean_delta_freq min_delta_freq
    n_freq_before_zero n_freq_after_zero n_freq_increased
    n_case_only_change n_repeat_before_token
    mean_len_before mean_len_after mean_len_delta
    mean_conf_replace mean_conf_append mean_conf_delete
    has_delete has_append has_merge has_transform
    mean_conf_gap min_conf_gap n_before_cap_midsent
  ].freeze

  module_function

  # log10 unigram frequency lookup (0.0 for unseen tokens).
  def logfreq(word, freq)
    return 0.0 if freq.nil? || word.nil?

    freq[word.downcase] || 0.0
  end

  def punct?(text)
    !text.nil? && !text.empty? && text.match?(/\A[[:punct:]]+\z/)
  end

  def label_kind(label)
    case label
    when /\A\$REPLACE_/ then :replace
    when /\A\$APPEND_/ then :append
    when "$DELETE" then :delete
    when /\A\$MERGE_/ then :merge
    when "$TRANSFORM_CASE_CAPITALIZE", "$TRANSFORM_CASE_LOWER" then :transform_case
    when /\A\$TRANSFORM_VERB_/ then :transform_verb
    else :other
    end
  end

  # Sentence feature vector from the applied edits.
  #
  # @param src [Array<String>] source tokens
  # @param applied [Array<Hash>] edit records (see GectorDecoder trace)
  #   each: { round:, label:, confidence:, keep_confidence:,
  #           before:, after: [tokens] }
  # @param freq [Hash, nil] lowercase word -> log10(count+1)
  # @return [Hash{String=>Float}]
  def features(src, applied, freq)
    fs = FEATURES.to_h { |name| [name, 0.0] }
    n = applied.length
    return fs if n.zero?

    confs = applied.map { |e| e[:confidence].to_f }
    keeps = applied.map { |e| e[:keep_confidence].to_f }
    margins = confs.zip(keeps).map { |c, k| c - k }
    n_tokens = [src.length, 1].max

    fs["n_edits"] = n.to_f
    fs["log_n_edits"] = Math.log(1 + n)
    rounds = applied.map { |e| e[:round].to_i }
    fs["n_rounds"] = rounds.uniq.length.to_f
    fs["max_round"] = rounds.max.to_f
    fs["frac_round1"] = rounds.count(1).to_f / n

    fs["min_conf"] = confs.min
    fs["mean_conf"] = confs.sum / n
    fs["max_conf"] = confs.max
    fs["sum_log_conf"] = confs.sum { |c| Math.log([c, 1e-4].max) }
    fs["mean_log_conf"] = fs["sum_log_conf"] / n
    fs["min_keep_conf"] = keeps.min
    fs["mean_keep_conf"] = keeps.sum / n
    fs["max_keep_conf"] = keeps.max
    fs["sum_log_keep"] = keeps.sum { |k| Math.log([k, 1e-4].max) }
    fs["min_margin"] = margins.min
    fs["mean_margin"] = margins.sum / n
    fs["max_margin"] = margins.max
    fs["sum_log_margin_ratio"] = confs.zip(keeps).sum do |c, k|
      Math.log([c, 1e-4].max) - Math.log([k, 1e-4].max)
    end

    kinds = applied.map { |e| label_kind(e[:label]) }
    fs["n_replace"] = kinds.count(:replace).to_f
    fs["n_append"] = kinds.count(:append).to_f
    fs["n_delete"] = kinds.count(:delete).to_f
    fs["n_transform_case"] = kinds.count(:transform_case).to_f
    fs["n_transform_verb"] = kinds.count(:transform_verb).to_f
    fs["n_merge"] = kinds.count(:merge).to_f
    fs["has_delete"] = fs["n_delete"].positive? ? 1.0 : 0.0
    fs["has_append"] = fs["n_append"].positive? ? 1.0 : 0.0
    fs["has_merge"] = fs["n_merge"].positive? ? 1.0 : 0.0
    fs["has_transform"] =
      (fs["n_transform_case"] + fs["n_transform_verb"]).positive? ? 1.0 : 0.0

    src_lower_counts = Hash.new(0)
    src.each { |w| src_lower_counts[w.downcase] += 1 }

    n_punct = 0
    n_closed = 0
    n_open_replace = 0
    n_word_append = 0
    n_punct_append = 0
    n_lt03 = 0
    n_lt05 = 0
    n_lt07 = 0
    freq_before = []
    freq_after = []
    deltas = []
    n_after_zero = 0
    n_increased = 0
    n_case_only = 0
    n_repeat = 0
    len_before = []
    len_after = []
    conf_replace = []
    conf_append = []
    conf_delete = []
    gaps = []
    n_before_cap_midsent = 0

    applied.each do |e|
      c = e[:confidence].to_f
      c2 = e[:second_confidence]
      gaps << (c - c2.to_f) if c2
      before = e[:before].to_s
      if e[:index].to_i.positive? && before.match?(/\A[A-Z]/)
        n_before_cap_midsent += 1
      end
      n_lt03 += 1 if c < 0.3
      n_lt05 += 1 if c < 0.5
      n_lt07 += 1 if c < 0.7
      kind = label_kind(e[:label])
      after_tokens = Array(e[:after])
      added_text = after_tokens.join(" ")
      first_after = after_tokens.first.to_s

      all_punct = !after_tokens.empty? && after_tokens.all? { |t| punct?(t) }
      n_punct += 1 if all_punct
      if (kind == :replace || kind == :merge) && !first_after.empty?
        if CLOSED_WORDS[first_after.downcase]
          n_closed += 1
        elsif kind == :replace && !all_punct
          n_open_replace += 1
        end
      end
      if kind == :append
        if all_punct
          n_punct_append += 1
        else
          n_word_append += 1
        end
      end

      fb = logfreq(before, freq)
      added_tokens = after_tokens.reject(&:empty?)
      fa_mean = if kind == :delete || added_tokens.empty?
                  0.0
                else
                  added_tokens.sum { |t| logfreq(t, freq) } / added_tokens.length
                end
      freq_before << fb
      freq_after << fa_mean
      deltas << (fa_mean - fb)
      n_after_zero += 1 if fa_mean.zero? && kind != :delete
      n_increased += 1 if fa_mean > fb
      if after_tokens.length == 1 && before.downcase == first_after.downcase && before != first_after
        n_case_only += 1
      end
      n_repeat += 1 if src_lower_counts[before.downcase] > 1
      len_before << before.length
      len_after << first_after.length
      conf_replace << c if kind == :replace
      conf_append << c if kind == :append
      conf_delete << c if kind == :delete
    end

    fs["n_punct_edit"] = n_punct.to_f
    fs["n_closed_edit"] = n_closed.to_f
    fs["n_open_replace"] = n_open_replace.to_f
    fs["n_word_append"] = n_word_append.to_f
    fs["n_punct_append"] = n_punct_append.to_f
    fs["n_conf_lt_03"] = n_lt03.to_f
    fs["n_conf_lt_05"] = n_lt05.to_f
    fs["n_conf_lt_07"] = n_lt07.to_f
    fs["n_tokens"] = n_tokens.to_f
    fs["edit_density"] = n.to_f / n_tokens
    unk = src.count { |w| logfreq(w, freq).zero? }
    fs["unk_rate_source"] = unk.to_f / n_tokens

    fs["mean_freq_before"] = freq_before.sum / n
    fs["min_freq_before"] = freq_before.min
    fs["mean_freq_after"] = freq_after.sum / n
    fs["min_freq_after"] = freq_after.min
    fs["mean_delta_freq"] = deltas.sum / n
    fs["min_delta_freq"] = deltas.min
    fs["n_freq_before_zero"] = freq_before.count(&:zero?).to_f
    fs["n_freq_after_zero"] = n_after_zero.to_f
    fs["n_freq_increased"] = n_increased.to_f
    fs["n_case_only_change"] = n_case_only.to_f
    fs["n_repeat_before_token"] = n_repeat.to_f
    fs["mean_len_before"] = len_before.sum.to_f / n
    fs["mean_len_after"] = len_after.sum.to_f / n
    fs["mean_len_delta"] = len_after.zip(len_before).sum { |a, b| a - b }.to_f / n
    fs["mean_conf_replace"] = conf_replace.empty? ? 0.0 : conf_replace.sum / conf_replace.length
    fs["mean_conf_append"] = conf_append.empty? ? 0.0 : conf_append.sum / conf_append.length
    fs["mean_conf_delete"] = conf_delete.empty? ? 0.0 : conf_delete.sum / conf_delete.length
    fs["mean_conf_gap"] = gaps.empty? ? 0.0 : gaps.sum / gaps.length
    fs["min_conf_gap"] = gaps.empty? ? 0.0 : gaps.min
    fs["n_before_cap_midsent"] = n_before_cap_midsent.to_f
    fs
  end

  # Score a feature hash with a gate model; returns p(accept) in [0,1].
  def gate_probability(model, feat)
    return 1.0 if feat["n_edits"].to_f.zero?

    raw = case model["format"]
          when "linear"
            score = model["intercept"].to_f
            model["features"].each_with_index do |name, i|
              x = feat.fetch(name, 0.0).to_f
              scale = model["scales"] ? model["scales"][i].to_f : 1.0
              mean = model["means"] ? model["means"][i].to_f : 0.0
              score += model["weights"][i].to_f * ((x - mean) / scale)
            end
            score
          when "gbdt"
            score = model["init"].to_f
            lr = model["learning_rate"].to_f
            model["trees"].each do |tree|
              node = 0
              while tree["left"][node].to_i >= 0
                f = model["features"][tree["feature"][node].to_i]
                x = feat.fetch(f, 0.0).to_f
                node = x <= tree["threshold"][node].to_f ? tree["left"][node].to_i : tree["right"][node].to_i
              end
              score += lr * tree["value"][node].to_f
            end
            score
          else
            raise ArgumentError, "unknown gate model format: #{model['format']}"
          end
    1.0 / (1.0 + Math.exp(-raw))
  end

  # Trace-preserving decode: same semantics as GectorDecoder#correct.
  class TracedDecoder

    def initialize(tokenizer:, model:, labels:, rounds: 4, min_confidence: 0.0,
                   label_thresholds: {}, margin: nil)
      @tokenizer = tokenizer
      @model = model
      @labels = labels
      @rounds = rounds
      @min_confidence = min_confidence
      @label_thresholds = label_thresholds
      @margin = margin
    end

    def threshold_for(label)
      @label_thresholds.fetch(label, @min_confidence)
    end

    def correct(words)
      tokens = words.dup
      applied = []
      @rounds.times do |r|
        findings = detect_with_confidence(tokens)
        changed = false
        findings.select do |f|
          gate = f[:confidence] >= threshold_for(f[:label])
          gate &&= f[:confidence] >= @margin * f[:keep_confidence] if @margin
          gate && f[:index] < tokens.length
        end
          .sort_by { |f| -f[:index] }
          .each do |f|
            before_token = tokens[f[:index]]
            result = apply(f[:label], tokens, f[:index], before_token)
            next if result.nil?

            tokens = result
            after_tokens = extract_after(f[:label], before_token)
            applied << { round: r + 1, index: f[:index], label: f[:label],
                         confidence: f[:confidence], keep_confidence: f[:keep_confidence],
                         second_confidence: f[:second_confidence],
                         before: before_token, after: after_tokens }
            changed = true
          end
        break unless changed
      end
      { corrected: tokens, applied: applied }
    end

    private

    def extract_after(label, before_token)
      case label
      when /\A\$REPLACE_(.+)\z/, /\A\$APPEND_(.+)\z/, /\A\$MERGE_(.+)\z/
        Regexp.last_match(1).split
      when "$DELETE" then []
      when "$TRANSFORM_VERB_S" then [inflect_s(before_token)]
      when "$TRANSFORM_VERB_ED" then [inflect_past(before_token)]
      when "$TRANSFORM_VERB_ING" then [inflect_ing(before_token)]
      when "$TRANSFORM_VERB_BASE" then [Kotoshu::Grammar::Morphology.uninflect_3sg(before_token)]
      when "$TRANSFORM_CASE_CAPITALIZE" then [before_token.capitalize]
      when "$TRANSFORM_CASE_LOWER" then [before_token.downcase]
      else []
      end
    end

    def detect_with_confidence(words)
      ids = tokenizer.encode_words(words)
      align = tokenizer.alignment(words)
      if tokenizer.is_a?(Kotoshu::Grammar::ByteBpe) && ids.length > 512
        ids = ids.take(512)
        align = align.take(512)
      end
      logits = model.predict({
                               "input_ids" => [ids],
                               "attention_mask" => [tokenizer.mask_for(ids)]
                             })["logits"][0]
      per_word = {}
      keep_id = labels.key("$KEEP").to_i
      align.each_with_index do |word_index, pos|
        next if word_index.nil?
        next if per_word.key?(word_index)

        row = logits[pos]
        next if row.nil?

        # Gem GectorDecoder computes `row.map { |v| Math.exp(v - row.max) }`
        # — row.max re-scanned per element (O(V^2) per token). Hoisting the
        # max is numerically identical and ~100x faster.
        best = 0
        best_v = -Float::INFINITY
        second = 0
        second_v = -Float::INFINITY
        row.each_with_index do |v, idx|
          if v > best_v
            second_v = best_v
            second = best
            best_v = v
            best = idx
          elsif v > second_v
            second_v = v
            second = idx
          end
        end
        mx = best_v
        exps = row.map { |v| Math.exp(v - mx) }
        sum = exps.sum
        per_word[word_index] = { label_id: best, confidence: exps[best] / sum,
                                 keep_confidence: exps[keep_id] / sum,
                                 second_confidence: exps[second] / sum }
      end
      per_word.filter_map do |index, pred|
        label = labels[pred[:label_id].to_s]
        next if label.nil? || label == "$KEEP"

        { index: index, label: label, confidence: pred[:confidence].round(4),
          keep_confidence: pred[:keep_confidence].round(4),
          second_confidence: pred[:second_confidence].round(4) }
      end
    end

    def apply(label, tokens, index, before_token)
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

    def inflect_s(word)
      Kotoshu::Grammar::Morphology.inflect_3sg(word)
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

    attr_reader :tokenizer, :model, :labels
  end
end

if $PROGRAM_NAME == __FILE__
  require "kotoshu"

  args = ARGV.dup
  positional = []
  opts = {}
  until args.empty?
    a = args.shift
    if a.start_with?("--")
      key = a.sub(/\A--/, "").tr("-", "_").to_sym
      opts[key] = args.shift
    else
      positional << a
    end
  end
  model_dir, input, output = positional
  abort "usage: en_accept_gate_decode.rb MODEL IN OUT [options]" unless model_dir && input && output

  rounds = (opts[:rounds] || ENV["ROUNDS"] || "4").to_i
  min_confidence = (opts[:min_confidence] || ENV["MIN_CONFIDENCE"] || "0.0").to_f
  margin = opts[:margin] || ENV["MARGIN"]
  margin = margin.nil? || margin.to_s.empty? ? nil : margin.to_f
  label_thresholds = {}
  if opts[:label_thresholds] && File.exist?(opts[:label_thresholds])
    label_thresholds = JSON.parse(File.read(opts[:label_thresholds]))["thresholds"] || {}
  end
  freq = nil
  if opts[:freq] && File.exist?(opts[:freq])
    freq = JSON.parse(File.read(opts[:freq]))
  end
  gate = nil
  if opts[:gate] && File.exist?(opts[:gate])
    gate = JSON.parse(File.read(opts[:gate]))
    if freq.nil? && gate["freq"]
      freq = gate["freq"]
    end
  end
  accept_threshold = opts[:accept_threshold] ? opts[:accept_threshold].to_f : nil
  trace_path = opts[:trace]

  require "onnxruntime"
  threads = (opts[:threads] || ENV["ORT_THREADS"] || "1").to_i
  labels = JSON.parse(File.read(File.join(model_dir, "labels.json")))
  tokenizer = Kotoshu::Grammar::SpmBpe.new(File.join(model_dir, "pieces.json"),
                                           File.join(model_dir, "charsmap.json"))
  onnx_model = OnnxRuntime::Model.new(File.join(model_dir, "gec-tagger.int8.onnx"),
                                      intra_op_num_threads: threads,
                                      inter_op_num_threads: 1)
  decoder = EnAcceptGate::TracedDecoder.new(tokenizer: tokenizer, model: onnx_model,
                                            labels: labels, rounds: rounds,
                                            min_confidence: min_confidence,
                                            label_thresholds: label_thresholds,
                                            margin: margin)

  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  trace_io = trace_path ? File.open(trace_path, "w") : nil
  n_sent = 0
  n_edited = 0
  n_accepted = 0
  gate_time = 0.0
  feat_time = 0.0

  File.open(output, "w") do |out|
    File.foreach(input) do |line|
      src = line.chomp.split
      if src.empty?
        out.puts
        if trace_io
          feat = EnAcceptGate.features([], [], freq)
          rec = { src: [], corr: [], n_edits: 0, applied: [], features: feat }
          rec[:gate_prob] = 1.0 if gate
          trace_io.puts(JSON.generate(rec))
          trace_io.flush
        end
        next
      end
      res = decoder.correct(src)
      corr = res[:corrected]
      applied = res[:applied]
      n_sent += 1
      n_edited += 1 unless applied.empty?

      ft0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      feat = EnAcceptGate.features(src, applied, freq)
      feat_time += Process.clock_gettime(Process::CLOCK_MONOTONIC) - ft0
      prob = nil
      accepted = true
      if gate
        gt0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        prob = EnAcceptGate.gate_probability(gate, feat)
        gate_time += Process.clock_gettime(Process::CLOCK_MONOTONIC) - gt0
        if accept_threshold
          accepted = prob >= accept_threshold
          n_accepted += 1 if accepted
        end
      end
      emitted = accepted ? corr : src
      out.puts emitted.join(" ")
      out.flush
      next unless trace_io

      rec = { src: src, corr: corr, n_edits: applied.length,
              applied: applied, features: feat }
      rec[:gate_prob] = prob.round(6) if prob
      rec[:accepted] = accepted if gate && accept_threshold
      trace_io.puts(JSON.generate(rec))
      trace_io.flush
    end
  end
  trace_io&.close
  elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
  warn "decoded #{n_sent} sentences (#{n_edited} edited, #{n_accepted} accepted) " \
       "-> #{output} in #{elapsed.round(1)}s " \
       "(feature #{(feat_time / [n_sent, 1].max * 1000).round(3)}ms/sent, " \
       "gate #{(gate_time / [n_sent, 1].max * 1000).round(3)}ms/sent)"
end
