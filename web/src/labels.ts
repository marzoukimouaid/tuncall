// Model labels (SLURP-TN intents and entity types, D-55a) in words a reader expects.
export const NAMES: Record<string, string> = {
  general_quirky: "Small talk",
  quirky: "Small talk",
  general_greet: "Greeting",
  greet: "Greeting",
  general_joke: "Joke",
  joke: "Joke",
  query: "Question",
  news_query: "News question",
  weather_query: "Weather question",
  alarm_query: "Alarm question",
  email_query: "Email question",
  takeaway_query: "Takeaway question",
  takeaway_order: "Order takeaway",
  alarm_set: "Set alarm",
  alarm_remove: "Remove alarm",
  addcontact: "Add contact",
  email_addcontact: "Add contact",
  querycontact: "Contact lookup",
  email_querycontact: "Contact lookup",
  sendemail: "Send email",
  email_sendemail: "Send email",
  personal_info: "Personal details",
  personal: "Personal details",
  timeofday: "Time of day",
  general_frequency: "Frequency",
};

/** "news_query" -> "News question"; any other snake_case code is spelled out; text is kept. */
export function label(code: string): string {
  if (code in NAMES) return NAMES[code];
  if (!/^[a-z]+(_[a-z]+)*$/.test(code)) return code;
  const s = code.replace(/_/g, " ");
  return s[0].toUpperCase() + s.slice(1);
}

/** No sentiment from the model means it heard nothing positive or negative. */
export const sentimentLabel = (s: string | null) => (s ? label(s) : "Neutral");
