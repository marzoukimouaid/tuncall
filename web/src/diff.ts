// D-60c: word-level differences between two transcripts of the same turn. Words outside the
// longest common subsequence are marked on each side.
export interface Word {
  word: string;
  same: boolean;
}

export function wordDiff(textA: string, textB: string): { a: Word[]; b: Word[] } {
  const a = textA.split(/\s+/).filter(Boolean);
  const b = textB.split(/\s+/).filter(Boolean);
  // lcs[i][j] = LCS length of a[i:] and b[j:]
  const lcs = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      lcs[i][j] = a[i] === b[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
  const outA: Word[] = [];
  const outB: Word[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      outA.push({ word: a[i++], same: true });
      outB.push({ word: b[j++], same: true });
    } else if (j >= b.length || (i < a.length && lcs[i + 1][j] >= lcs[i][j + 1])) {
      outA.push({ word: a[i++], same: false });
    } else {
      outB.push({ word: b[j++], same: false });
    }
  }
  return { a: outA, b: outB };
}
