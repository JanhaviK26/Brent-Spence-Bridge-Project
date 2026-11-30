# Retrieval diagnosis

Ranks are the parent’s place after child scores are expanded, on the rebuilt index. A hit at k=5 needs every key fact inside those five parents. Nothing here was used to change weights, queries, or prompts.

## q35 — strain storage across the piers

Question: How is strain storage split across the piers?

Fact: `pier 1 and pier 4`

Where it lives: 4.2.3 Database Schema and Design, 96 words. The sentence says the Ironton data is currently placed at pier 1 and pier 4 on the website. It does not say “split” or “storage.”

| Retriever | Rank of 4.2.3 | In top 5 |
|---|---|---|
| dense | 7 | no |
| bm25 | outside the top 20 | no |
| hybrid | 14 | no |
| hybrid rerank | 5 | yes |

Cause: vocabulary mismatch on a short parent. The question’s words (strain, storage, split) are not the words in that sentence (placed, position, pier 1 and pier 4). Dense and BM25 rank gauge and results sections first. The cross-encoder is the only one that brings 4.2.3 into the top 5, at rank 5. The parent is not long.

## q06 — LSTM versus feedforward, and the window lengths

Question: How does the LSTM autoencoder differ from the feedforward model and what sequence lengths were used?

Facts: `forget gate` and `6 and 12`

Where they live: `forget gate` is only in 4.3.3 LSTM Autoencoder (389 words). `6 and 12` is in 4.3.7 Model Training and Configuration (527 words) and also in 4.3.9. Both 4.3.3 and 4.3.7 have to be in the top 5.

| Retriever | 4.3.3 | 4.3.7 | Hit |
|---|---|---|---|
| dense | 2 | 1 | yes |
| bm25 | 6 | 5 | no |
| hybrid | 4 | 1 | yes |
| hybrid rerank | 6 | 1 | no |

Cause: the facts are split across two sections. 4.3.7 is easy for every retriever because the question says “sequence lengths.” `forget gate` is one phrase in 4.3.3, and the question never says “forget.” BM25 and the cross-encoder leave 4.3.3 at rank 6, one place outside the cutoff. Neither parent is over 800 words.

## Multiplexer paraphrases

Original question (q03): What does the AM16/32B multiplexer do in the hardware layout?

Facts that all have to appear: `AM16/32B`, `mechanical relays`, `4x16`. The only parent with the relays and the 4x16 mode is 3.1.3 AM16/32B Multiplexer, 196 words. The original question ranks that parent 1 for every retriever.

Paraphrase A: Why is a channel switcher placed between the gauges and the vibrating-wire module?

| Retriever | Rank of 3.1.3 |
|---|---|
| dense | 8 |
| bm25 | 15 |
| hybrid | 8 |
| hybrid rerank | 9 |

Paraphrase B: How can one logger read many gauges without a wire for every channel?

| Retriever | Rank of 3.1.3 |
|---|---|
| dense | 14 |
| bm25 | 2 |
| hybrid | 7 |
| hybrid rerank | 5 |

Cause: vocabulary mismatch. Paraphrase A says “channel switcher” and “vibrating-wire module,” which line up with the AVW200 section and the literature review, not with “multiplexer,” “mechanical relays,” or “4x16.” 3.1.3 stays outside the top 5 for every retriever. Paraphrase B still avoids those names. BM25 matches “logger” and “gauges” well enough to rank 3.1.3 second, and the cross-encoder puts it at 5, so that wording is a hit only for hybrid rerank. Dense keeps ranking the neighboring wiring section (3.2.1) first.
