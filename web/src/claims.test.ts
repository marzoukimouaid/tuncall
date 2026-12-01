import { expect, test } from "vitest";
import readme from "../../README.md?raw";
import { DIARIZATION, INTENT } from "./claims";

const block = (name: string) => readme.split(`<!-- ${name}:start -->`)[1].split(`<!-- ${name}:end -->`)[0];

test("diarization claim matches the README phase4 telephone table", () => {
  const telephone = block("phase4").split("**telephone**")[1];
  expect(telephone).toContain(`(${DIARIZATION.calls} simulated conversations`);
  expect(telephone).toMatch(new RegExp(`\\| turbo-lora-r32 \\| known \\| ${DIARIZATION.der} \\[`));
});

test("intent claim matches the README phase5 table", () => {
  const p5 = block("phase5");
  const row = `| qwen3-4b-lora | ASR transcript | `;
  const line = p5.split("\n").find((l) => l.startsWith(row));
  expect(line).toContain(`| ${INTENT.accuracy} [${INTENT.ciLow}, ${INTENT.ciHigh}] |`);
  expect(p5).toContain(`frozen test-domain, ${INTENT.utterances} utterances`);
});
