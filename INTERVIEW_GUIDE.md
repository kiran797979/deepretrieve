# DeepRetrieve interview guide

## Pipeline

Documents split into offset-preserving passages. Separate word and character TF-IDF matrices score a query. Nonzero candidates enter reciprocal-rank fusion, then a modest exact-term coverage bonus changes order. Each returned passage is checked against its source substring.

## Discussion questions

1. Why can character n-grams recover `photovolatic` when word TF-IDF cannot?
2. Why is reciprocal-rank fusion useful when different retrievers have different score scales?
3. What does an exact citation span prove, and what does it leave unproven?
4. How would you evaluate cross-language search, semantic paraphrases, and long documents?
5. How would you prevent query leakage or corpus memorization in a larger benchmark?
