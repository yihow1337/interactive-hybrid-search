# Speaking script (English): term project presentation, Dec 16

An Interactive Hybrid Search System with Relevance Feedback and Search-Result Clustering  
邱翊豪 112590044・林維信 112590011・陳冠宇 112590025・廖威昌 112590031

- Slides: `presentation_en_notes.pptx` is the same deck as `presentation.pptx`, with this script in the speaker notes (the notes of slide 8 say how to play the demo video). The Chinese script is in `逐字稿.md` and in the notes of `presentation.pptx`.
- The demo is a recorded video with its own English narration and subtitles, `demo_3min_en_sub_v3.mp4` (2 min 54 s; `demo_3min_en_v3.mp4` is the same without subtitles). The voice is synthesized from a recording of a team member's own voice, so nobody reads while it plays. What it says is in `demo_script_en.md`; that file also has short lines to read yourself with the silent `demo_3min.mp4` if the sound cannot be used.
- Estimated time: slides 8 min 30 s + demo 3 min 15 s = **about 11 min 45 s** at 130 words a minute; the demo figure is the video (2 min 54 s) plus switching windows and the closing lines. At a slower 115 words a minute it is about 12 min 55 s. The limit is 15 minutes: rehearse once with a timer.
- Suggested split: 翊豪 takes slides 1–5 and 9–12 (about 7 min), 維信 takes slides 6–7 and the demo (about 4 min 45 s). This is only a suggestion. If one person presents, delete the lines marked [Hand-over].
- The script uses short sentences and easy words. The names on the slides (BM25, RRF, cross-encoder, Rocchio …) are kept; the tables below show how to say them.
- Text in [square brackets] is a direction. Do not read it out.
- The names in the first sentence are written in Chinese: say them the way you normally introduce yourselves in English.

## How to say it

| Written | Say |
|---|---|
| nDCG@10 | "n-D-C-G at ten"; after the first time, just "n-D-C-G" |
| 0.215, 0.0294 | digit by digit: "zero point two one five", "zero point zero two nine four" |
| 1 / (60 + rank) | "one over sixty plus the rank" |
| BM25 | "B-M twenty-five" |
| TF-IDF, c-TF-IDF | "T-F I-D-F", "c T-F I-D-F" |
| RRF, RM3, LLM, API | letter by letter: "R-R-F", "R-M three", "L-L-M", "A-P-I" |
| BGE-M3 | "B-G-E M three" |
| FAISS | "face" |
| UMAP, HDBSCAN | "you-map", "H-D-B-scan" |
| Rocchio | "ROCK-ee-oh" |
| BEIR | "beer" |
| SciFact, NFCorpus | "sigh-fact", "N-F corpus" |
| ClueWeb09 | "clue web oh nine" |
| SQLite | "S-Q-lite" |
| llama 3.2 | "llama three point two" |
| p-value 0.062 | "p value, zero point zero six two" |
| α, β, γ (Q&A) | "alpha, beta, gamma" |
| HNSW (Q&A) | "H-N-S-W" |

Words to practise (the part in capitals is the strong part):

| Word | Sounds like |
|---|---|
| query | KWEER-ee |
| hybrid | HIGH-brid |
| vector | VEK-ter |
| relevant, relevance | REL-uh-vunt, REL-uh-vuns |
| sparse, dense | sparss, denss |
| cross-encoder | cross en-KOH-der |
| tokenizer | TOH-kun-eye-zer |
| Boolean | BOO-lee-un |
| expansion | ik-SPAN-shun |
| suggestion | suh-JES-chun |
| significant | sig-NIF-ih-kunt |
| simulate | SIM-yoo-late |
| residual | rih-ZID-joo-ul |
| milliseconds | MIL-ih-sek-undz |
| obesity | oh-BEE-sih-tee |
| diabetes | dye-uh-BEE-teez |
| insulin | IN-suh-lin |
| vegan diets | VEE-gun DYE-uts |

## Before the talk

1. Open `demo_3min_en_sub_v3.mp4` (it is in the same folder as this script) in a video player: full screen, paused at the start, repeat off, sound on. Play a few seconds in the room to check that it can be heard, then go back to the start.
2. At slide 8, switch to the player and press play. The video speaks for itself. When it ends, switch back to the slides and say the closing lines.
3. If the sound cannot be used, play the silent `demo_3min.mp4` and read the short lines under "Without sound" in `demo_script_en.md`.
4. If you want to show the live system in Q&A: run `start.bat` before the talk and wait for the green **models ready** at the top right.

## Timing

| Slide | Content | Speaker | Estimate |
|---|---|---|---|
| 1 | Title | 翊豪 | 25 s |
| 2 | From homework prototype to interactive search system | 翊豪 | 40 s |
| 3 | The pipeline | 翊豪 | 45 s |
| 4 | Hybrid search and re-ranking (functions 1 and 2) | 翊豪 | 50 s |
| 5 | Relevance feedback (function 3) | 翊豪 | 1 min 05 s |
| 6 | Query expansion (function 4) | 維信 | 50 s |
| 7 | Clustering and the topic map (function 5) | 維信 | 40 s |
| 8 | Demo video | 維信 | 3 min 15 s |
| 9 | Results: search | 翊豪 | 1 min 05 s |
| 10 | Results: relevance feedback | 翊豪 | 1 min |
| 11 | Lessons and limits | 翊豪 | 45 s |
| 12 | Summary | 翊豪 | 30 s |
| | Total | | **11 min 45 s** |

## Slide 1: Title

*翊豪 · about 25 s*

Hello, Professor, and hello, everyone. I'm 邱翊豪, and these are my teammates: 林維信, 陳冠宇 and 廖威昌.

Our project is Option 1, a system project. We took our homework search system and made it a hybrid search system with user feedback.

On the right is the real system. We will show it in a short video.

## Slide 2: From homework prototype to interactive search system

*翊豪 · about 40 s*

On the left is the part we kept from the homework: the inverted index in SQLite, the tokenizer, BM25 and TF-IDF ranking, and Boolean and phrase queries.

The index format is the same, so the new system can open the homework's ClueWeb09 index.

On the right are the five new functions from our proposal: hybrid search, re-ranking, relevance feedback, query expansion, and clustering with a topic map.

You will see the numbers one to five again in the corner of the next slides.

## Slide 3: The pipeline

*翊豪 · about 45 s*

This is the whole pipeline. A query becomes two things: a list of terms with weights, and a BGE-M3 vector.

The top path runs BM25 on the homework index. The bottom path searches the vectors with FAISS. RRF combines the two top-100 lists, and a cross-encoder re-ranks the top 50.

The orange line is the user. Marked results and chosen new terms go back into the query, and the same pipeline runs again.

Our test script calls the same function, so we test what we demo.

## Slide 4: Hybrid search and re-ranking (functions 1 and 2)

*翊豪 · about 50 s*

For hybrid search and re-ranking, we have three ideas.

One: combine ranks, not scores. BM25 scores and cosine scores use different scales. So RRF only uses ranks. Each list adds one over 60 plus the rank.

Here is a real result: rank 1 in BM25, rank 17 in dense. One over 61 plus one over 77 is 0.0294.

Two: we encode all documents offline. A search only encodes the query, in 20 to 30 milliseconds.

Three: the cross-encoder is slow, so it only re-ranks the top 50. For a long page, it reads the title and the part with the most query terms.

## Slide 5: Relevance feedback (function 3)

*翊豪 · about 1 min 05 s*

The third function is relevance feedback. The user marks results as relevant or not relevant. Then the Rocchio formula updates both query vectors.

The sparse side uses the TF-IDF vectors from Homework 2. In the middle picture, blue is the original terms. Green is the new terms from feedback.

The dense side does the same with the BGE-M3 vectors. On the map, the star is the query. It moves toward the marked documents.

The key idea is in the yellow box at the bottom left. The cross-encoder only reads the original query text. It cannot see the user's marks. If it sets the final order alone, nDCG is only 0.163. When we also use the Rocchio rank, it is 0.244.

[Hand-over: delete if one person presents] My teammate will go on.

## Slide 6: Query expansion (function 4)

*維信 · about 50 s*

The fourth function is query expansion. RM3 picks 10 terms from the top 10 results. A local LLM, llama 3.2, gives more terms in its own request, so the search stays fast.

The key point: the terms are only suggestions. One click adds a term. One more click removes it.

Why? When RM3 runs on every query, nDCG goes up by 0.022 on NFCorpus, but goes down by 0.042 on SciFact. This is query drift.

So we have four guards: the user decides, at most 10 terms, lower weights for new terms, and no very common terms.

## Slide 7: Clustering and the topic map (function 5)

*維信 · about 40 s*

The fifth function is clustering. We use the saved vectors of the top 100 results again. UMAP makes the vectors smaller, HDBSCAN finds the groups, and c-TF-IDF gives each group a label. It takes about 0.3 seconds.

On the right is a real topic map, with topics like vegan diets, meat and eggs, and insulin resistance. Each group has its own colour and shape, so the map works without colour.

Now, a short video of the real system.

## Slide 8: Demo video

*維信 · video 2 min 54 s*

[Play `demo_3min_en_sub_v3.mp4`. It has its own narration; the text is in `demo_script_en.md`. When the video ends, switch back to the slides and say:]

An exact string like this needs the inverted index. This is why we do hybrid search. That is the end of the demo.

[Hand-over: delete if one person presents] Back to my teammate for the results.

## Slide 9: Results: search

*翊豪 · about 1 min 05 s*

[Hand-over: delete if one person presents] Thank you. Now the results.

We test on the two BEIR test sets you just saw, SciFact and NFCorpus. The score is nDCG at 10.

The dark grey bar is BM25 on the homework index. It is close to the BM25 scores in other papers.

Three results. One: hybrid beats BM25 alone and dense alone on both sets. But on SciFact, the gain is significant only with re-ranking.

Two: re-ranking helps on SciFact, from 0.706 to 0.745. It does not help on NFCorpus, and it adds about 0.85 seconds. So you can turn it off.

Three: expansion can help or hurt. RM3 on every query helps NFCorpus but hurts SciFact. LLM terms give a small gain on both.

## Slide 10: Results: relevance feedback

*翊豪 · about 1 min*

How do we test feedback? We simulate a user. The top 10 results get their true labels, Rocchio updates the query, and the system searches again.

But marked documents always move to the top, and the score would look too good. So we use the residual collection: we take those 10 documents out and only score the rest.

Light bars are before feedback, blue bars are after. On NFCorpus, nDCG goes up by 72 to 86 percent for all four systems, and all are significant.

SciFact gets better too. But it has about one relevant document per query, so only a few dozen queries still have something to find. For hybrid plus re-ranking, the p-value is 0.062. That is not significant.

## Slide 11: Lessons and limits

*翊豪 · about 45 s*

Three lessons.

One: let the user control expansion. If the system adds terms by itself, it can hurt.

Two: feedback must reach the last step. If not, the re-ranker removes most of the gain. We found this halfway.

Three: speed is a budget. We encode offline, re-rank only 50, and cluster only 100. This keeps one search at about one second.

And the limits. The sparse side only works for English, and the feedback test uses a simulated user. Also, we chose the feedback weight on the test sets, and the LLM is a small model.

## Slide 12: Summary

*翊豪 · about 30 s*

To close, three numbers.

SciFact: from 0.682 with the homework BM25 to 0.745 with hybrid search and re-ranking.

NFCorpus: one round of feedback moves nDCG on unseen documents from 0.131 to 0.244.

Speed: search takes about 25 milliseconds, and about 0.85 seconds with re-ranking.

Thank you. We are happy to take your questions.

## Q&A: questions you may get

**Why doesn't re-ranking help on NFCorpus?**

NFCorpus queries are very short topic titles, often just two or three words. One query has many relevant documents, and many of them are only loosely related. A cross-encoder looks at one pair at a time and asks: does this document answer this query? That works well on SciFact, where a query is a full claim. It does not help much for short topic queries. So we let the user turn re-ranking off.

**How did you choose the weight 4 for the Rocchio rank after feedback?**

We tried 0, 1, 2, 4 and 8. The numbers are on slide 14. 4 is the best on SciFact. On NFCorpus it is only 0.005 below the best. To be honest, we chose it on the two test sets. We had no extra validation set. So that number may be a little too high. It is one of our limits.

**Why RRF and not a weighted sum of the scores?**

BM25 scores can be any size, but cosine scores are never above 1. To add them, we must first put them on one scale and then tune a weight. RRF only uses ranks, so there is nothing to tune. For k we use 60, the usual value in other papers.

**Why does RM3 hurt on SciFact?**

We think the reason is this. SciFact has about one relevant document per query. But RM3 treats all top 10 results as relevant. So most of its terms come from documents that are not relevant, and they pull the query away. NFCorpus has many relevant documents per query, so the top 10 are better, and RM3 helps.

**Why are the scores on the feedback slide much lower than on the slide before?**

Because we take out the top 10 of every query, and most relevant documents are in that top 10. The ones that are left are harder to find. So you cannot compare the numbers on the two slides. You can only compare before feedback and after feedback.

**Does the system support Chinese?**

The dense side can read Chinese, because BGE-M3 works for many languages. But the sparse side uses the homework's English tokenizer. It cannot split Chinese text into words. So for now, the whole system is English only.

**Why exact vector search, and not an approximate index like HNSW?**

Our biggest collection has only about 31,000 documents. Exact search takes a few milliseconds to a few tens of milliseconds. A faster index like HNSW would not help, and it would miss a few results.

**Which parts did you write yourselves, and which are existing libraries?**

The inverted index, BM25, and Boolean and phrase queries are our homework code. For this project we wrote RRF, Rocchio, RM3, spelling correction, the scoring code, the whole search pipeline, the API and the front end. We did not write the models: BGE-M3, the re-ranker and llama 3.2. We also use the libraries FAISS, UMAP, HDBSCAN and BERTopic.

**What if the user marks a result by mistake?**

Click the same button again to remove the mark. "Clear" removes all marks. You can also change alpha, beta and gamma on the screen. And gamma, the weight for not-relevant documents, is only 0.15. Beta, for relevant ones, is 0.75. So one wrong mark does little harm.

## If you run short of time

Drop these in order. Together they save about 1 min 05 s.

1. Demo: stop the video at 2:28, after step 5. Do not show step 6 (ClueWeb09); just say "That is the end of the demo." (about 35 s)
2. Slide 4: the second idea (about 10 s)
3. Slide 9: the two sentences about the dark grey bar (about 10 s)
4. Slide 11: the last sentence (the last two limits) (about 10 s)
5. Slide 2: the last sentence (the corner numbers) (about 5 s)
