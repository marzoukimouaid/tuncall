// D-60j: the landing page's demo call. Written for the page (not a recording) and labelled as
// a sample there. Tags only use labels the shipped models can output (SLURP-TN intents and
// entity types, D-55a), so lines with no fitting intent have none. French loanwords are in
// Arabic script (D-10). Word timings are made up: real calls have none (D-23a), so the
// dashboard's player estimates them from turn times (D-60k).

import type { PlayerLine } from "./Player";

const SCRIPT: {
  speaker: 1 | 2;
  text: string;
  intent: string | null;
  sentiment: PlayerLine["sentiment"];
  entities?: [number, number, string][]; // first word, last word, type
}[] = [
  {
    speaker: 1,
    text: "عسلامة، معاك سارة من خدمة الحرفاء، كيفاش نجم نعاونك؟",
    intent: "general_greet",
    sentiment: null,
  },
  {
    speaker: 2,
    text: "عسلامة، الكونكسيون متاعي مقصوصة من البارح وما رجعتش.",
    intent: null,
    sentiment: "negative",
    entities: [[5, 5, "date"]],
  },
  {
    speaker: 1,
    text: "باهي، تنجم تعطيني نومرو العقد متاعك؟",
    intent: null,
    sentiment: null,
  },
  {
    speaker: 2,
    text: "إيه، النومرو هو ثلاثة سبعة واحد ثمانية.",
    intent: null,
    sentiment: null,
    entities: [[3, 6, "personal_info"]],
  },
  {
    speaker: 1,
    text: "شكرا، نشوف في السيستام… فما عطب في الحومة متاعك، باش يتصلح اليوم قبل الستة متاع العشية.",
    intent: null,
    sentiment: "positive",
    entities: [[11, 15, "time"]],
  },
  { speaker: 2, text: "باهي يعيشك، ربي يعينك.", intent: null, sentiment: "positive" },
];

const WORD_S = 0.36;
const GAP_S = 0.7;

export function demoLines(): PlayerLine[] {
  let t = 0.5;
  return SCRIPT.map((l) => {
    const words = l.text.split(" ").map((w, i) => {
      const entity = l.entities?.find(([a, b]) => i >= a && i <= b)?.[2] ?? null;
      const word = { w, start: t, end: t + WORD_S, entity };
      t += WORD_S;
      return word;
    });
    const line: PlayerLine = {
      speaker: l.speaker - 1,
      name: `S${l.speaker}`,
      role: l.speaker === 1 ? "agent" : "customer",
      intent: l.intent,
      sentiment: l.sentiment,
      tags: [...new Set(l.entities?.map((e) => e[2]))],
      words,
      start: words[0].start,
      end: t,
    };
    t += GAP_S;
    return line;
  });
}

export const DEMO = demoLines();
export const DEMO_TOTAL = DEMO[DEMO.length - 1].end + GAP_S;
