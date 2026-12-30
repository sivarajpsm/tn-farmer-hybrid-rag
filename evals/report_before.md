# Evaluation report

18 questions, 5 setups

## Results

| Setup | Hit@1 | Hit@3 | Term recall | Grounded | Average time |
|---|---|---|---|---|---|
| FAISS | 94% | 94% | 94% | 93% | 3704 ms |
| Graph | 50% | 69% | 56% | 54% | 2366 ms |
| BM25 | 69% | 81% | 83% | 86% | 2664 ms |
| Hybrid | 75% | 81% | 83% | 80% | 3370 ms |
| Hybrid + BM25 | 75% | 81% | 83% | 80% | 3464 ms |

## Hit@3 for each type of question

| Setup | exact | relation | paraphrase |
|---|---|---|---|
| FAISS | 100% | 100% | 80% |
| Graph | 86% | 100% | 20% |
| BM25 | 100% | 100% | 40% |
| Hybrid | 100% | 100% | 40% |
| Hybrid + BM25 | 100% | 100% | 40% |

## Can we trust the live winner?

The winner had the right chunk in first place in 80% of the questions.

## Searches that missed the right chunk

- q01 Graph: "What subsidy is there for tractors?" needs ['state_5'], got []
- q11 FAISS: "money help when rain destroys my crop" needs ['central_4'], got ['central_0_1', 'central_0_2', 'state_1']
- q11 Graph: "money help when rain destroys my crop" needs ['central_4'], got ['state_1', 'central_0_1', 'state_8']
- q11 BM25: "money help when rain destroys my crop" needs ['central_4'], got ['state_8', 'state_11', 'central_0_2']
- q11 Hybrid: "money help when rain destroys my crop" needs ['central_4'], got ['state_1', 'state_8', 'central_0_1']
- q11 Hybrid + BM25: "money help when rain destroys my crop" needs ['central_4'], got ['state_1', 'state_8', 'central_0_1']
- q13 Graph: "Can I borrow money to start a dairy?" needs ['central_0_4'], got []
- q13 BM25: "Can I borrow money to start a dairy?" needs ['central_0_4'], got []
- q14 Graph: "I want to keep my harvest and sell later when the price is better" needs ['central_0_2'], got ['central_3', 'state_8', 'state_1']
- q14 BM25: "I want to keep my harvest and sell later when the price is better" needs ['central_0_2'], got ['central_3', 'state_1']
- q14 Hybrid: "I want to keep my harvest and sell later when the price is better" needs ['central_0_2'], got ['state_1', 'central_3', 'state_8']
- q14 Hybrid + BM25: "I want to keep my harvest and sell later when the price is better" needs ['central_0_2'], got ['state_1', 'central_3', 'state_8']
- q15 Graph: "new improved rice varieties for my field" needs ['central_2'], got ['state_4', 'state_9', 'central_1']
- q15 Hybrid: "new improved rice varieties for my field" needs ['central_2'], got ['state_4', 'state_1', 'central_1']
- q15 Hybrid + BM25: "new improved rice varieties for my field" needs ['central_2'], got ['state_1', 'state_4', 'central_1']
