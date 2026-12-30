# frozen_string_literal: true

# Raw gem-runtime parity + forward-bench probe for the static-int8 lane
# (kotoshu/kotoshu#461). Prints per-word top-5 label logits for ONE sentence
# through the shipped gem serving path (same onnxruntime gem + SpmBpe encoder
# the decoder uses). eval_static_int8_job.py runs it on the fp16 artifact and
# the static-int8 artifact to separate "the quantized model differs" from
# "the gem's ORT runtime mis-executes the quantized kernels" (the 2026-10-29
# x86 law for dynamic int8, which shipped flat logits). With PROBE_REPEAT=N
# it also times N single-sentence forward passes (the model cost isolated
# from the Ruby decoder's 5000-label softmax loop).
#
# Usage: ruby -I/app/lib -rkotoshu scripts/quant_static_probe.rb MODEL_DIR SENTENCE
#   env: PROBE_REPEAT=N (optional; default 0 = one timed forward)
require "json"
require "kotoshu"

model_dir, text = ARGV
abort "usage: quant_static_probe.rb MODEL_DIR SENTENCE" unless model_dir && text

tagger = Kotoshu::Grammar::Tagger.from_dir(model_dir)
words = text.split
ids = tagger.tokenizer.encode_words(words)
mask = tagger.tokenizer.mask_for(ids)
predict = lambda do
  tagger.model.predict({
                         "input_ids" => [ids],
                         "attention_mask" => [mask]
                       })["logits"][0]
end

repeat = (ENV["PROBE_REPEAT"] || "0").to_i
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
logits = predict.call
secs = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
times = []
if repeat > 0
  2.times { logits = predict.call }
  repeat.times do
    t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    logits = predict.call
    times << (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t)
  end
end
finite = logits.all? { |row| row.all? { |v| v.finite? } }
align = tagger.tokenizer.alignment(words)
per_word = {}
align.each_with_index do |wi, pos|
  next if wi.nil? || per_word.key?(wi)

  row = logits[pos]
  top = row.each_with_index.max_by(5) { |v, _| v }
  per_word[wi] = top.map { |v, i| [tagger.labels[i.to_s], v.to_f.round(4)] }
end
row0 = logits[0]
sorted = times.sort
out = {
  model_dir: model_dir,
  words: words.length,
  tokens: ids.length,
  finite: finite,
  logits_rows: logits.length,
  row0_min: row0.min.to_f.round(4),
  row0_max: row0.max.to_f.round(4),
  forward_seconds: secs.round(4),
  per_word_top5: words.each_with_index.map { |w, i| [w, per_word[i]] }
}
if times.any?
  out[:median_forward_seconds] = sorted[sorted.length / 2].round(4)
  out[:mean_forward_seconds] = (sorted.sum / sorted.length).round(4)
  out[:repeats] = times.length
end
puts JSON.generate(out)
