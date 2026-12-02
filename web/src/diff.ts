// D-60c, D-60n: word-level differences between two transcripts of the same turn. Repeated
// output (a decoding loop) is collapsed to one copy with a count first, and words are
// compared after Arabic spelling normalization, so only real differences are marked.
export interface Word {
  word: string; // one word, or a repeated phrase
  same: boolean;
  times: number; // > 1: the word or phrase was said this many times in a row
}

const FOLD: Record<string, string> = { أ: "ا", إ: "ا", آ: "ا", ٱ: "ا", ة: "ه", ى: "ي" };

/** Mirrors tuncall.eval.normalize_arabic: spelling variants and punctuation don't count. */
export const normalize = (s: string) =>
  s
    .normalize("NFKC")
    .replace(/[أإآٱةى]/g, (c) => FOLD[c])
    .replace(/[ـًٰ-ٟ]/g, "")
    .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660))
    .replace(/[۰-۹]/g, (d) => String(d.charCodeAt(0) - 0x06f0))
    .toLowerCase()
    .replace(/\p{P}/gu, " ")
    .replace(/\s+/g, " ")
    .trim();

/** Runs of a word or phrase (up to 6 words) said 3 or more times in a row become one token.
 * Two in a row is left alone: Darija doubles words ("لا لا", "باهي باهي"). */
export function collapse(words: string[]): { word: string; times: number }[] {
  const keys = words.map(normalize);
  const out: { word: string; times: number }[] = [];
  let i = 0;
  while (i < words.length) {
    let best = { n: 1, k: 1 };
    for (let n = 1; n <= 6 && i + n <= words.length; n++) {
      let k = 1;
      while (
        i + (k + 1) * n <= words.length &&
        keys.slice(i + k * n, i + (k + 1) * n).join(" ") === keys.slice(i, i + n).join(" ")
      )
        k++;
      if (k >= 3 && n * k > best.n * best.k) best = { n, k };
    }
    out.push({ word: words.slice(i, i + best.n).join(" "), times: best.k });
    i += best.n * best.k;
  }
  return out;
}

export function wordDiff(textA: string, textB: string): { a: Word[]; b: Word[]; changes: number } {
  // a token that is only punctuation ("؟") is not a word
  const words = (t: string) => t.split(/\s+/).filter((w) => normalize(w));
  const a = collapse(words(textA));
  const b = collapse(words(textB));
  const ka = a.map((w) => `${normalize(w.word)}×${w.times}`);
  const kb = b.map((w) => `${normalize(w.word)}×${w.times}`);
  // lcs[i][j] = LCS length of a[i:] and b[j:]
  const lcs = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      lcs[i][j] = ka[i] === kb[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
  const outA: Word[] = [];
  const outB: Word[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && ka[i] === kb[j]) {
      outA.push({ ...a[i++], same: true });
      outB.push({ ...b[j++], same: true });
    } else if (j >= b.length || (i < a.length && lcs[i + 1][j] >= lcs[i][j + 1])) {
      outA.push({ ...a[i++], same: false });
    } else {
      outB.push({ ...b[j++], same: false });
    }
  }
  // a substitution marks a word on both sides but is one difference
  const only = (ws: Word[]) => ws.filter((w) => !w.same).length;
  const changes = Math.max(only(outA), only(outB));
  return { a: outA, b: outB, changes };
}

/** A loop inside one word ("بييييي…", hundreds of letters) is cut to a few repeats so it
 * fits the column; `length` is the original letter count for a tooltip. */
export function shorten(word: string): { text: string; cut: boolean } {
  const text = word.replace(/(.{1,3}?)\1{7,}/gu, "$1$1$1…");
  return { text, cut: text !== word };
}
