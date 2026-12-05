# Earned, Not Lucky — CS 646 final presentation: speaker notes

One block per slide, in order. The bracketed times add up to 5:00 for the video.

## 1. Earned, Not Lucky

[0:00–0:15] One sentence: search agents are trained against a fixed retriever, and recent work trains retrievers from the agent’s own trajectories. We asked whether three signals the agent already gives away for free can make that retriever better. Spoiler: the signals are real, the gains are not, and that is the interesting part.

## 2. A frozen agent gives away three signals for free

[0:15–0:50] Prior retrievers for agents keep a trajectory because the answer was right, hand the retriever whole chunks of history, and use a second large LLM to label passages. Each of our three questions replaces one of those with a signal the frozen agent already exposes. The agent is never updated, so any change comes from the retriever.

## 3. Everything frozen except 25K parameters

[0:50–1:20] Say why frozen: it makes every comparison attributable. Mention that all choices were made on 200 held-out development questions, and that each of our conditions has a baseline that differs in exactly one thing.

## 4. Yes. Both premises hold.

[1:20–1:50] This was our go/no-go gate and it passed. A sizeable share of correct answers is not backed by full evidence, and attention does know which passage is gold, far above chance. The caveat matters later: attention adds almost nothing beyond what the retriever’s ranking already says.

## 5. Dropping lucky trajectories changes nothing

[1:50–2:25] The comparison that answers RQ1 is row C2 against row C1. Intervals: plus 0.2 with interval minus 0.0 to plus 0.5, and minus 0.3 with interval minus 0.5 to minus 0.0. Why: the weak positives are the retriever’s own top three, so C1 and C2 only differ in which trajectories they keep.

## 6. Attention weights tie uniform weights, and shuffled ones

[2:25–2:55] Same trajectories, same negatives, same adapter; only the weight on each positive changes. Attention carries information, as the premise slide showed, but it does not help as a training weight here. The shuffle control is what tells us this is insensitivity, not a bad attention signal.

## 7. It picks sensible sentences, but the reasoning already has them

[2:55–3:30] New-gold recall is the share of not-yet-seen gold passages found in the top three. The primary comparison is B6 against B2. Also point at B0 versus B1: adding the original question helps by 5 points on HotpotQA and hurts by 7 on MuSiQue. That leads to the next slide.

## 8. The primary comparisons sit on zero

[3:30–3:50] One picture for the whole study. Blue is HotpotQA, orange is MuSiQue. The top rows are the comparisons that answer each research question, and they are all at zero. The bottom row shows the attention signal is not noise.

## 9. The retriever’s input format, and two traps it set

[3:50–4:20] This is the methodological contribution. The largest effect in the project is one we did not plan to test. And two controls, same input and size-matched, turned apparent wins for evidence filtering into nulls.

## 10. Does any of it change the agent’s answers?

[4:20–4:40] Three things. One: adding the question does nothing for HotpotQA answers and costs five points on MuSiQue, so the replay warning was right for MuSiQue. Two: a small adapter trained on the agent’s own runs gives about two points on MuSiQue. Three: that gain is the same with or without evidence filtering, so RQ1’s answer does not change. Caveat if asked: the baseline row mixes two machines, so differences under about two points against it are weak; the C2 versus C1 comparison is from one machine.

## 11. Does it carry to other agents? No retriever separates from E5

[optional, about 0:15; if you use it, trim 0:15 from the setup slide] We also ran two other released agents on 500 questions each. Nothing separates from plain E5, including the two retrievers that were trained for agents. So the main conclusions are not specific to one agent, at this model size.

## 12. The signals are real. The interventions are not useful here.

[4:40–5:00] Close with the one-sentence answer, the main condition on it, and what we would do next: full encoder fine-tuning for C1 versus C2, a reranker that can use the Recall@20 gains from history, and more agents.

## 13. [One real trajectory, shown in 20 seconds]

Script to write: “Here is what one run looks like. The agent asks, reads three passages, asks again, answers. In this run it answered correctly although it never saw the second gold passage. That is a lucky trajectory.”

## 14. [Who did what]

Keep this to 10 seconds in the video, or show it without narration at the end.
