# Demo video narration (English)

Term project presentation, Dec 16 · slide 8 · speaker: 維信  
Video: `demo_3min_en_sub_v3.mp4` (2 min 54 s, English narration and subtitles) · without subtitles: `demo_3min_en_v3.mp4` · without sound: `demo_3min.mp4`  
The script for the whole talk is in `script_en.md`; the Chinese narration is in `demo逐字稿.md`.

## How to use it

1. Open `demo_3min_en_sub_v3.mp4` (it is in the same folder as this file) in a video player: full screen, paused at the start, repeat off, sound on. Play a few seconds in the room to check that it can be heard, then go back to the start.
2. Slide 7 ends with "Now, a short video of the real system." Then switch to the player and press play. The video speaks for itself: the narration below is already in it, and the subtitles show the same words. The voice is synthesized from a recording of a team member's own voice.
3. When the video ends, switch back to the slides and say the closing lines under "After the video".
4. Below, the bold text is the video time, followed by what is on screen during that time; the next line is what the video says then.
5. The video was recorded on this computer on 2026-12-14. The numbers in the narration are the numbers on the screen.
6. If the sound cannot be used, go to "Without sound" near the end of this file.
7. Text in [square brackets] is a direction. Do not read it out.

## Step 1: Hybrid search and re-ranking (SciFact) (video 0:00–0:43)

> **0:00–0:07**　Switch to SciFact, choose **BM25**, turn **Neural re-ranking** off, click the first sample query

Let's start with SciFact. Our query is a science claim about obesity.

> **0:07–0:21**　BM25 results: nDCG@10 is 0.215; at 0:16 the list scrolls to rank 7 (tagged "judged relevant")

With BM25 alone, nDCG is only 0.215. The first relevant document is at rank 7, because it shares few words with the query.

> **0:21–0:25**　Click on **Dense**: 0.497

Dense search gets 0.497.

> **0:25–0:36**　Click on **Hybrid**: 0.606; at 0:28 the pointer is on "BM25 #7 · Dense #2" under result 1; at 0:34 **Neural re-ranking** is turned on

Hybrid search reaches 0.606. BM25 put this document at rank 7, but now it is first.

> **0:36–0:43**　After re-ranking: 0.666; at 0:39 the pointer is on "Cross-encoder 1319 ms" in the timing row

Re-ranking brings it to 0.666, but this step takes most of the time.

## Step 2: Topic map (NFCorpus) (video 0:43–1:07)

> **0:43–0:49**　Switch to NFCorpus, click the sample query "Diabetes as a Disease of Fat Toxicity"; the page says "Searching…" for about 3 s

Next is NFCorpus, with a query about diabetes and fat.

> **0:49–0:56**　Results appear; at 0:51 the page scrolls to the topic map; the pointer goes to the legend, then to the star

The topic map puts the top 100 results into 8 groups, and the star is our query.

> **0:56–1:07**　Click on "resistance, insulin, liver" in the legend: 11 results are left; at 1:02 **By topic**; at 1:04 **show all**

When I click one topic, the list shows only that group. The "By topic" view lists every group.

## Step 3: Relevance feedback (video 1:07–1:48)

> **1:07–1:13**　Back at the top; the pointer is on nDCG@10, 0.122

At first, nDCG is only 0.122.

> **1:13–1:25**　**Not relevant** on results 1, 2 and 3; scroll down, **Relevant** on 8 and 9; at 1:25 **Search again with feedback**

I mark the first three results as not relevant, and results 8 and 9 as relevant. Then I search again with feedback.

> **1:25–1:34**　nDCG@10 is now 0.431; at 1:31 the list scrolls to rank 9 (tagged "judged relevant")

Now nDCG jumps to 0.431, and rank 9 is a new relevant document.

> **1:34–1:39**　The sparse query vector on the right; the green bars are the terms added by feedback

Rocchio added the green terms to the query.

> **1:39–1:43**　The topic map; the star is labelled "query after feedback"

On the map, the query star has moved too.

> **1:43–1:48**　Back at the top; the pointer is on the note under the scores

This score also counts my marked documents, so it looks high.

## Step 4: Query expansion (video 1:48–2:01)

> **1:48–1:53**　**Query expansion** on the right: the pointer goes to **From the top results**, then to **From the LLM**

The expansion terms come from RM3 on top, and the LLM below.

> **1:53–2:01**　Click on "insulin resistance": nDCG@10 goes to 0.446 and the term appears under the search box

When I click "insulin resistance", nDCG goes up to 0.446.

## Step 5: Spelling, phrase and Boolean queries (video 2:01–2:28)

> **2:01–2:06**　`diabtes insullin` is typed and sent; the results fade for about 3 s

Now I type a query with a spelling mistake.

> **2:06–2:15**　"Did you mean diabetes insulin?" appears; it is clicked at 2:10; new results at 2:13

The system asks "Did you mean", and one click fixes the query.

> **2:15–2:21**　`"insulin resistance" AND obesity` is typed and sent; about 3 s of waiting

Now I type a phrase in quotes, then AND obesity.

> **2:21–2:28**　47 results; the pointer is on the count, then on the snippet of result 1

Only 47 results are left, and each one has both the phrase and obesity.

## Step 6: The homework collection, ClueWeb09 (video 2:28–2:54)

> **2:28–2:37**　Switch to ClueWeb09 (homework); at 2:34 click the sample query "arnold arboretum"; the page says "Searching…" for about 3 s

Last is ClueWeb09 from the homework, with 31,000 web pages on the index we built.

> **2:37–2:43**　Results appear and the list scrolls: the top results are all Arnold Arboretum pages

I search for a garden, and the top results are all its own pages.

> **2:43–2:46**　Click the sample query "112590044"; about 3 s of waiting

Now I search for a student ID.

> **2:46–2:54**　Under result 1: "BM25 #1 · Dense #81"; the video stays on this picture until it ends at 2:54

Dense search puts this page at rank 81, but BM25 puts it first, so it stays first.

## After the video

You say these lines yourself.

[Switch back to the slides.] An exact string like this needs the inverted index. This is why we do hybrid search. That is the end of the demo.

[Hand-over: delete if one person presents] Back to my teammate for the results.

## Without sound: reading it yourself

Play `demo_3min.mp4` (no sound) and say these short lines instead. The sentences above are too long to read aloud in the time the video gives. These lines fit their times at 130 words a minute with room to spare, and still fit at 115 words a minute. Start each line when its time comes and finish before the next one. If you fall behind, press the space bar to pause, finish the line, and play again. What is on screen at each time is listed in the steps above.

| Video time | Say |
|---|---|
| 0:00–0:07 | First, SciFact. The query is a science claim about obesity. |
| 0:07–0:21 | BM25 only: 0.215. The first relevant document is at rank 7. It shares few words with the query. |
| 0:21–0:25 | Dense search: 0.497. |
| 0:25–0:36 | Hybrid: 0.606. BM25 put this result at rank 7. Now it is first. |
| 0:36–0:43 | Re-ranking on: 0.666. It takes most of the time. |
| 0:43–0:49 | Next, NFCorpus: a query about diabetes and fat. |
| 0:49–0:56 | The topic map puts the top 100 results into 8 groups. |
| 0:56–1:07 | I click one topic: the list shows only that group. "By topic" lists every group. |
| 1:07–1:13 | Here nDCG is only 0.122. |
| 1:13–1:25 | I mark the first three as not relevant, and 8 and 9 as relevant. Then I search again. |
| 1:25–1:34 | nDCG is now 0.431. Rank 9 is new and relevant. |
| 1:34–1:39 | Rocchio added the green terms. |
| 1:39–1:43 | The star has moved too. |
| 1:43–1:48 | This score also counts my marked documents. |
| 1:48–1:53 | Expansion: RM3 on top, LLM below. |
| 1:53–2:01 | I click "insulin resistance". nDCG goes to 0.446. |
| 2:01–2:06 | Now I type a wrong spelling. |
| 2:06–2:15 | The system asks "Did you mean". One click fixes it. |
| 2:15–2:21 | Now a phrase in quotes, AND obesity. |
| 2:21–2:28 | Only 47 results are left. Each has the phrase and obesity. |
| 2:28–2:37 | Last, ClueWeb09 from the homework: 31,000 web pages on our own index. |
| 2:37–2:43 | The top results are all the garden's own pages. |
| 2:43–2:46 | Now a student ID. |
| 2:46–2:54 | Dense: rank 81. BM25: rank 1. So it stays first. |

How to say the names:

| Written | Say |
|---|---|
| nDCG | "n-D-C-G" |
| 0.215 | digit by digit: "zero point two one five" |
| BM25 | "B-M twenty-five" |
| RM3, LLM | "R-M three", "L-L-M" |
| Rocchio | "ROCK-ee-oh" |
| SciFact, NFCorpus | "sigh-fact", "N-F corpus" |
| ClueWeb09 | "clue web oh nine" |

Words to practise (the part in capitals is the strong part):

| Word | Sounds like |
|---|---|
| query | KWEER-ee |
| hybrid | HIGH-brid |
| relevant, relevance | REL-uh-vunt, REL-uh-vuns |
| sparse, dense | sparss, denss |
| expansion | ik-SPAN-shun |
| obesity | oh-BEE-sih-tee |
| diabetes | dye-uh-BEE-teez |
| insulin | IN-suh-lin |

## If something goes wrong

- The video does not play: go to the last appendix slide and talk through the screenshots in the same order.
- There is no sound: see "Without sound" above.
- You are short of time: stop the video at 2:28, after step 5. Do not show step 6 (ClueWeb09); just say "That is the end of the demo." This saves about 35 s.
