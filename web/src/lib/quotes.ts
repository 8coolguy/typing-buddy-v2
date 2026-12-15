export type Quote = { id: string; text: string; author: string; tags: string[] };
export type LengthFilter = "short" | "medium" | "long" | "any";

const LIMITS: Record<LengthFilter, [number, number]> = {
  short: [0, 100],
  medium: [101, 250],
  long: [251, Infinity],
  any: [0, Infinity],
};

let cache: Promise<Quote[]> | null = null;

export function loadQuotes(): Promise<Quote[]> {
  cache ??= fetch(`${import.meta.env.BASE_URL}data/quotes.json`)
    .then((r) => {
      if (!r.ok) throw new Error(`Could not load quotes (${r.status})`);
      return r.json();
    })
    .then((d: { quotes: Quote[] }) => d.quotes);
  return cache;
}

export function pickQuote(quotes: Quote[], filter: LengthFilter, avoidId?: string): Quote {
  const [min, max] = LIMITS[filter];
  let pool = quotes.filter((q) => q.text.length >= min && q.text.length <= max && q.id !== avoidId);
  if (pool.length === 0) pool = quotes;
  return pool[Math.floor(Math.random() * pool.length)];
}
