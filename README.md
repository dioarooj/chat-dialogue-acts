# Chat Dialogue Acts: what is each message in a chat room *doing*?

A message like "where r u from?" asks a question, "lol" shows emotion and "gotta go" closes the conversation. Recognising these **dialogue acts** is a basic step for any dialogue system or social robot that has to decide how to respond. This project trains and compares dialogue-act classifiers on real, messy online chat and asks how well they generalise across chat sessions and age groups.

**Research questions**
1. How far do simple, fast text classifiers get on 14 dialogue acts in informal chat?
2. Do character n-grams (emoticons, "lol", shouting in caps) help beyond words?
3. Does knowing the **previous message** help, e.g. to tell a "yes" answer from a statement?
4. Does a model trained on one age group's chat room transfer to another?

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

## Findings

- **Formulaic acts are nearly solved.** Greetings, emotions, wh-questions, goodbyes and statements all reach F1 above 0.8 with a linear model, because they have strong surface cues ("hi", ":)", "where", "bye").
- **Character n-grams and words are complementary.** Each alone gives about 0.55 macro-F1; together they reach 0.58.
- **Context helps a little, and where you would expect.** Adding the previous post raises macro-F1 by only 0.006 overall, but Accept (+0.02), Reject (+0.03) and Clarify (+0.04) gain most: these acts only make sense as reactions to something.
- **The hard acts are the responsive ones.** Continuer, Clarify, Reject and yAnswer stay below 0.42 F1. They are rare and their meaning depends on what came before, often several turns back or in a parallel thread of the chat.
- **Room matters, and data size matters more.** Models trained on the small 30s room (612 posts) transfer worst; the 20s and adults rooms (the two largest after 40s) transfer best. Teens → 40s is the weakest pair (0.39), which fits the idea that chat style differs across age groups, but with one to four sessions per room this is a hint, not a result.

## Try it

```bash
pip install -r requirements.txt
python -m src.experiments          # all experiments, about 5–10 min on a laptop CPU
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
src/predict.py       trains the best model on everything and tags new messages
results/             metrics (JSON) and figures
```

## Limitations

- The corpus is from 2006 chat rooms; slang and emoji use have changed a lot since.
- Chat rooms interleave several conversations, so "the previous post" is often not the post being answered. Thread disentanglement would make the context feature more useful.
- Some posts are offensive; the corpus is used as is.

## Next steps

- Fine-tune a small transformer (e.g. DistilRoBERTa) under the same leave-one-session-out protocol and compare against the SVM.
- Use the last *k* posts by other users as context instead of only the previous post.
- Apply the tagger to human–robot interaction transcripts, together with [emotion-in-dialogue](https://github.com/dioarooj/emotion-in-dialogue), to see which dialogue acts carry the most emotion.

## Reference

Forsyth, E. N. and Martell, C. H. (2007). *Lexical and Discourse Analysis of Online Chat Dialog.* International Conference on Semantic Computing (ICSC).

## Licence

Code: MIT. The NPS Chat Corpus keeps its original licence.
