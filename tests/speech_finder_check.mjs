// This tries the page's SpeechFinder on made-up sound and on one recorded sentence, and exits 1 on the first failure.
// tests/test_speech_finder.py runs it with node. The class is read out of the page, so the page stays one file.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const page = readFileSync(join(here, "..", "backtalk", "web", "index.html"), "utf8");
const classSource = page.slice(page.indexOf("class SpeechFinder {"), page.indexOf("// The listener lives"));
const SpeechFinder = new Function(classSource + "; return SpeechFinder;")();

const RATE = 48000, BLOCK = 128;
let seed = 7;
const random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };   // the same noise every run
const noise = (level) => (random() * 2 - 1) * level * 1.732;

const quiet = (seconds) => Float32Array.from({ length: seconds * RATE }, () => noise(0.001));
const breath = (seconds) => Float32Array.from({ length: seconds * RATE }, () => noise(0.08));
function rumble(seconds) {
  // Noise with only its low part kept, as wind on a microphone is.
  let held = 0;
  return Float32Array.from({ length: seconds * RATE }, () => { held += (noise(3) - held) * 0.008; return held; });
}
function voice(seconds, pitch = 140) {
  // A pitch and its overtones, as a vowel is, with a little noise on it.
  return Float32Array.from({ length: seconds * RATE }, (_, i) => {
    let sample = noise(0.004);
    for (let overtone = 1; overtone <= 8; overtone++) sample += (0.06 / overtone) * Math.sin(2 * Math.PI * pitch * overtone * i / RATE);
    return sample;
  });
}
function recordedSentence() {
  const wav = readFileSync(join(here, "fixtures", "spoken-sentence.wav"));
  const samples = new Int16Array(wav.buffer, wav.byteOffset + 44, (wav.length - 44) / 2);   // 16 kHz, mono, 16-bit
  return Float32Array.from({ length: samples.length * 3 }, (_, i) => samples[Math.floor(i / 3)] / 32768);
}

function heard(...sounds) {
  const finder = new SpeechFinder(RATE), events = [];
  let at = 0;
  for (const sound of sounds) {
    for (let from = 0; from + BLOCK <= sound.length; from += BLOCK) {
      for (const event of finder.feed(sound.slice(from, from + BLOCK))) {
        events.push({ type: event.type, at: at / RATE, seconds: event.samples ? event.samples.length / RATE : 0 });
      }
      at += BLOCK;
    }
  }
  return events;
}

let failures = 0;
function check(what, passed, events) {
  console.log(`${passed ? "ok  " : "FAIL"} ${what}${passed ? "" : "  " + JSON.stringify(events)}`);
  if (!passed) failures += 1;
}
const kinds = (events) => events.map((event) => event.type).join(" ");

let events = heard(quiet(1), breath(1.5), quiet(1.5));
check("a breath opens nothing", events.length === 0, events);

events = heard(quiet(1), rumble(1.5), quiet(1.5));
check("wind on the microphone opens nothing", events.length === 0, events);

events = heard(quiet(1), voice(0.8), quiet(0.25), voice(0.6), quiet(1.5));
check("two words with a short pause are one clip", kinds(events) === "start clip" && events[1].seconds > 2.0, events);
check("speech starts within 0.2 s of the voice", events.length > 0 && events[0].at < 1.2, events);

events = heard(quiet(1), voice(0.8), quiet(1.5), voice(0.6), quiet(1.5));
check("two sentences with a long pause are two clips", kinds(events) === "start clip start clip", events);

events = heard(quiet(1), voice(0.18), quiet(1.5));
check("a short word such as 'stop' is a clip", kinds(events) === "start clip", events);

events = heard(quiet(1), voice(0.8), breath(1.2), quiet(1.5));
check("a breath after a sentence does not keep it open", kinds(events) === "start clip" && events[1].at < 3.0, events);

events = heard(quiet(1), breath(0.6), voice(0.8), quiet(1.5));
check("a sentence right after a breath is still heard", kinds(events) === "start clip", events);

events = heard(quiet(1), voice(0.8, 95), quiet(1.5), voice(0.8, 260), quiet(1.5));
check("a low voice and a high voice are both heard", kinds(events) === "start clip start clip", events);

events = heard(quiet(1), recordedSentence(), quiet(1.5));
check("a recorded sentence is one clip that holds all of it", kinds(events) === "start clip" && events[1].seconds > 2.75, events);

process.exit(failures ? 1 : 0);
