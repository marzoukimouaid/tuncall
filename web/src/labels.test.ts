import { expect, test } from "vitest";
import { NAMES, label, sentimentLabel } from "./labels";

test("model codes read as words; other text is left alone", () => {
  expect(label("general_quirky")).toBe("Small talk");
  expect(label("news_query")).toBe("News question");
  expect(label("personal_info")).toBe("Personal details");
  expect(label("alarm_set")).toBe("Set alarm");
  expect(label("time_zone")).toBe("Time zone");
  expect(label("Offer: غير موجود")).toBe("Offer: غير موجود");
  expect(sentimentLabel(null)).toBe("Neutral");
  expect(sentimentLabel("positive")).toBe("Positive");
});

// the shipped intent model's labels (checkpoints/phase5/qwen/intent/final/labels.json)
const INTENTS = ["addcontact", "alarm_query", "alarm_remove", "alarm_set", "email_addcontact",
  "email_query", "email_querycontact", "email_sendemail", "general_greet", "general_joke",
  "general_quirky", "greet", "joke", "news_query", "query", "querycontact", "quirky",
  "sendemail", "takeaway_order", "takeaway_query", "weather_query"];

test("every intent the model can output has a written name", () => {
  for (const i of INTENTS) expect(NAMES, i).toHaveProperty(i);
});
