# Chat Dialogue Acts: what is each message in a chat room *doing*?

A message like "where r u from?" asks a question, "lol" shows emotion and "gotta go" closes the conversation. Recognising these **dialogue acts** is a basic step for any dialogue system or social robot that has to decide how to respond. This project trains and compares dialogue-act classifiers on real, messy online chat and asks how well they generalise across chat sessions and age groups.

**Research questions**
1. How far do simple, fast text classifiers get on 14 dialogue acts in informal chat?
2. Do character n-grams (emoticons, "lol", shouting in caps) help beyond words?
3. Does knowing the **previous message** help, e.g. to tell a "yes" answer from a statement?
4. Does a model trained on one age group's chat room transfer to another?
5. Does a neural model written from scratch, reading several earlier messages, beat the linear models?
6. Which dialogue acts carry emotion, and does a tagger trained on chat rooms work on everyday conversation?

## Data

The [NPS Chat Corpus](https://faculty.nps.edu/cmartell/NPSChat.htm) (Forsyth & Martell, 2007), shipped with NLTK: 15 anonymised chat sessions from age-specific rooms (teens, 20s, 30s, 40s, adults). After dropping server messages (JOIN, PART, ...) there are **7,935 human posts** labelled with 14 dialogue acts. User names are replaced by a `<user>` token.

| Act | Posts | Act | Posts |
|---|---|---|---|
| Statement | 3,185 | Emphasis | 190 |
| Greet | 1,363 | Continuer | 168 |
| Emotion | 1,106 | Reject | 159 |
| ynQuestion | 550 | yAnswer | 108 |
| whQuestion | 533 | nAnswer | 72 |
| Accept | 233 | Clarify | 38 |
| Bye | 195 | Other | 35 |

The classes are very imbalanced, so **macro-F1** (every act counts equally) is the main metric.

## Results

### 1. Leave-one-session-out

Each model is trained on 14 sessions and tested on the held-out one, 15 times; predictions are pooled before scoring. This is stricter than a random split, because consecutive posts in a session share topics and people.

| Model | Features | Accuracy | Macro-F1 |
|---|---|---|---|
| Majority class | none | 0.401 | 0.041 |
| Complement Naive Bayes | word 1–2-grams | 0.712 | 0.465 |
| Logistic regression | word 1–2-grams | 0.762 | 0.561 |
| Logistic regression | char 1–5-grams | 0.757 | 0.545 |
| Linear SVM | word + char | 0.794 | 0.576 |
| Linear SVM | word + char + previous post | **0.798** | **0.582** |

Word tokens keep punctuation and emoticons (`?`, `!`, `:)`), and character n-grams keep case, so "WHAT" and "what" look different.

**Per-act F1 of the best model**

| Greet | Emotion | whQuestion | Statement | Bye | ynQuestion | Emphasis | nAnswer | Accept | yAnswer | Other | Reject | Clarify | Continuer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.93 | 0.88 | 0.84 | 0.83 | 0.82 | 0.76 | 0.59 | 0.55 | 0.49 | 0.41 | 0.37 | 0.36 | 0.19 | 0.16 |

![Confusion matrix](results/figures/confusion_matrix_best.png)

### 2. Cross-room transfer

Linear SVM (word + char) trained on all posts of one room and tested on each other room. Rows: trained on; columns: tested on.

![Cross-room transfer](results/figures/cross_room_transfer.png)

### 3. How much context helps

Same protocol, word+char SVM, adding the last *k* human posts (each as its own bag of words, weighted 0.5/*j* for the *j*-th post back) or only the last post written by *another* user ([`src/context.py`](src/context.py), [`context.json`](results/context.json)). "Responsive acts" is the mean F1 of the six acts that react to something earlier: Accept, Reject, yAnswer, nAnswer, Clarify, Continuer.

| context | macro-F1 | responsive acts F1 |
|---|---:|---:|
| none | 0.576 | 0.348 |
| previous post | **0.582** | **0.359** |
| last 2 posts | 0.577 | 0.352 |
| last 3 posts | 0.575 | 0.349 |
| last 5 posts | 0.572 | 0.339 |
| last post by another user | 0.580 | 0.350 |

### 4. A neural tagger written from scratch, with conversation context

[`src/neural.py`](src/neural.py) is a PyTorch model built without pretrained parts. Each post is encoded by word and character convolutions (characters keep case and punctuation, so ":)", "?!" and "LOL" are visible). For context, the current post and the three posts before it are encoded the same way, with a flag for posts by the same user, and a GRU reads them in order; the act is predicted from the GRU state together with the current post. Same leave-one-session-out protocol, 3 seeds, trained on a 4-core CPU.

| model | macro-F1 (mean ± sd, 3 seeds) | responsive acts F1 | CPU time |
|---|---:|---:|---:|
| linear SVM, word + char, previous post (best above) | **0.582** | **0.359** | under a minute |
| neural, current post only | 0.574 ± 0.001 | 0.324 | 14 min |
| neural, current post + 3 earlier posts | 0.573 ± 0.004 | 0.331 | 39 min |

Results in [`neural.json`](results/neural.json). The neural model is about as good as the SVM on the formulaic acts (Greet 0.92, Emotion 0.85, whQuestion 0.84) and a little better on Continuer (0.22 with context, against 0.16), but worse on Reject and nAnswer, which are rare.

### 5. Dialogue acts and emotion

NPS Chat has no emotion labels beyond its "Emotion" act, so this part uses [DailyDialog](https://aclanthology.org/I17-1099/) (Li et al., 2017), where every turn of 12,376 everyday English dialogues (97,651 turns, after removing dialogues that appear twice) has a gold dialogue act (inform, question, directive, commissive) and a gold emotion ([`src/emotion_acts.py`](src/emotion_acts.py), [`emotion_acts.json`](results/emotion_acts.json)).

![Emotion by dialogue act in DailyDialog](results/figures/emotion_by_act.png)

| act of the turn | turns with an emotion | 95% interval (resampling dialogues) |
|---|---:|---|
| commissive (promise, accept, refuse) | **26.0%** | 23.8–27.4% |
| inform | 21.7% | 20.8–23.3% |
| directive (request, suggest) | 10.0% | 9.0–11.1% |
| question | 9.7% | 8.3–10.2% |

- **Questions and requests are rarely emotional, but when a question is, it is surprise.** 61% of all surprise turns are questions ("Really? Are you sure?"), against 12% of happiness turns; the adjusted residual for question × surprise is +53. Happiness goes with commissives and informs (accepting an invitation, sharing news), sadness and disgust with informs. Act and emotion are clearly related but far from interchangeable (Cramér's V 0.17 for act × emotional, 0.25 for act × which emotion).
- **Emotion follows emotion more than it follows the act.** A reply is emotional 52% of the time after an emotional turn and 12% after a neutral one. The act of the previous turn matters less: after a neutral question only 7% of replies are emotional, after a neutral inform or commissive about 14%.

**Does the chat-room tagger transfer?** The word+char SVM trained on all of NPS Chat tagged the 7,105 DailyDialog test turns. Its two question acts find DailyDialog's questions with precision 0.86 and recall 0.78 (F1 0.82), but a one-line rule, "the turn contains a question mark", does better (F1 0.88, recall 0.98), because 98% of DailyDialog questions are written with one while chat users often leave it out. Its "Emotion" act almost never fires (0.08% of emotional turns): in chat rooms that act means "lol", ":)" and "hehe", not emotion put into words. Emotion in chat and emotion in conversation are different things to a model, and a chat-trained tagger is no emotion detector.

## Findings

- **Formulaic acts are nearly solved.** Greetings, emotions, wh-questions, goodbyes and statements all reach F1 above 0.8 with a linear model, because they have strong surface cues ("hi", ":)", "where", "bye").
- **Character n-grams and words are complementary.** Each alone gives about 0.55 macro-F1; together they reach 0.58.
- **Context helps a little, and where you would expect.** Adding the previous post raises macro-F1 by only 0.006 overall, but Accept (+0.02), Reject (+0.03) and Clarify (+0.04) gain most: these acts only make sense as reactions to something.
- **The hard acts are the responsive ones.** Continuer, Clarify, Reject and yAnswer stay below 0.42 F1. They are rare and their meaning depends on what came before, often several turns back or in a parallel thread of the chat.
- **More context does not help a linear model.** Only the previous post helps, and only a little; each further post adds more noise than signal. Taking the last post by someone else instead, which is more likely to be the post being answered, did not help either.
- **A neural model trained from scratch does not beat the linear model here.** With 7,935 posts, word and character convolutions reach the same macro-F1 as the SVM (0.574 against 0.576 without context), and reading three earlier posts with a GRU adds nothing overall (0.573), although it helps the responsive acts slightly (+0.007). The data, not the model, is the limit: the responsive acts have 38 to 233 examples each.
- **Questions are rarely emotional, except for surprise.** In everyday dialogue, a quarter of commissives and a fifth of informs carry an emotion, but only a tenth of questions, and those are mostly surprised ("Really?"). Whether a reply is emotional depends far more on whether the turn before it was.
- **Training room matters.** Models trained on the small 30s room (612 posts) transfer worst and the 20s and adults rooms transfer best, but the largest room (40s) is only average, so size alone does not explain it. Teens → 40s is the weakest pair (0.39), which fits the idea that chat style differs across age groups, but with one to four sessions per room this is a hint, not a result.

## Try it

```bash
pip install -r requirements.txt
python -m src.experiments          # linear models and cross-room transfer, about 5–10 min on a laptop CPU
python -m src.context              # context sweep, about 3 min
python -m src.neural               # neural tagger, 3 seeds, about 50 min on a 4-core CPU
python -m src.emotion_acts         # DailyDialog analysis and transfer (downloads DailyDialog on first use)
python -m pytest -q tests
python -m src.predict "hey everyone" "where r u from?" "lol" "yes" "ok cool" "gotta go, bye all"
```

```
Greet        hey everyone
whQuestion   where r u from?
Emotion      lol
yAnswer      yes
Accept       ok cool
Bye          gotta go, bye all
```

The corpus is downloaded through NLTK on first use.

## Repository layout

```
src/data.py          loads NPS Chat, drops server messages, adds previous-post context
src/models.py        feature pipelines and classifiers
src/experiments.py   leave-one-session-out and cross-room experiments
src/context.py       how many earlier posts help the linear model
src/neural.py        word+char CNN post encoder and GRU over earlier posts, in PyTorch from scratch
src/dailydialog.py   loads DailyDialog (gold act and emotion per turn) from a pinned mirror
src/emotion_acts.py  emotion by dialogue act, and transfer of the chat tagger to DailyDialog
src/predict.py       trains the best model on everything and tags new messages
tests/               unit tests (data, context, association measures, neural model)
results/             metrics (JSON) and figures
```

## Limitations

- The corpus is from 2006 chat rooms; slang and emoji use have changed a lot since.
- Chat rooms interleave several conversations, so "the previous post" is often not the post being answered. Thread disentanglement would make the context feature more useful.
- Some posts are offensive; the corpus is used as is.

## Next steps

- Fine-tune a small pretrained transformer (e.g. DistilRoBERTa) under the same leave-one-session-out protocol; the from-scratch models suggest that most of the remaining errors need knowledge of language that 7,000 posts cannot teach.
- Disentangle the interleaved conversations of a chat room first, so that context means the post actually being answered.
- Train an emotion model and a dialogue-act model jointly on DailyDialog, together with [emotion-in-dialogue](https://github.com/dioarooj/emotion-in-dialogue), since emotion and act inform each other.

## References

Li, Y., Su, H., Shen, X., Li, W., Cao, Z. and Niu, S. (2017). *DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset.* IJCNLP.

Forsyth, E. N. and Martell, C. H. (2007). *Lexical and Discourse Analysis of Online Chat Dialog.* International Conference on Semantic Computing (ICSC).

## Licence

Code: MIT. The NPS Chat Corpus and DailyDialog keep their original licences (DailyDialog: CC BY-NC-SA 4.0).
