# frozen_string_literal: true

# Cross-check: the gem's own GectorDecoder#correct / #correct_nbest /
# #select_nbest on a small sample, so the Python-scored en_stack_decode
# candidate sets can be compared against the shipped gem API.
#
# Usage: ruby -I<gem lib> -rkotoshu gem_check.rb MODEL_DIR IN.txt OUT.jsonl MC
require "json"

model_dir, input, output, mc = ARGV[0], ARGV[1], ARGV[2], ARGV[3]
abort "usage: gem_check.rb MODEL_DIR IN.txt OUT.jsonl MC" unless mc

tagger = Kotoshu::Grammar::Tagger.from_dir(
  model_dir, session_options: { intra_op_num_threads: 8,
                                inter_op_num_threads: 1 }
)
decoder = Kotoshu::Grammar::GectorDecoder.new(
  tagger: tagger, rounds: 4, min_confidence: mc.to_f, accept_head: false
)

File.open(output, "w") do |out|
  File.foreach(input).with_index do |line, index|
    words = line.chomp.split
    greedy = decoder.correct(words)[:corrected]
    res = decoder.correct_nbest(words, top_k: 3, gray_floor: 0.05,
                                       max_promote: 2)
    selected = decoder.select_nbest(words, res[:candidates])
    out.puts JSON.generate({
                             id: index,
                             baseline: res[:baseline],
                             greedy: greedy,
                             candidates: res[:candidates].map do |c|
                               { kind: c[:kind], tokens: c[:tokens],
                                 delta_channel: c[:delta_channel] }
                             end,
                             selected_channel: selected[:tokens]
                           })
  end
end
warn "gem_check wrote #{output}"
