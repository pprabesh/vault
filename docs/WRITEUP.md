# Vault: a company assistant that can't leak what you can't see

**Vault answers HR and policy questions with Claude, using only what the person asking is
allowed to see.** It runs over a made-up 200-person robotics company with two offices, 20
policy documents, and HR tables for holidays, PTO, the directory and salaries. Employees,
managers and HR ask the same assistant and get different, correct answers, with citations,
and it says "I don't know" instead of guessing.

The interesting part isn't the chat. It's the guarantees around it, and the evals that
measure them.

## Results

Claude Haiku 5.5 answers; Claude Sonnet 5.5 judges. 21 December 2026.

| Set | Questions | Leaks | Right behaviour | Correct (judge) | Cost per answer |
| --- | --- | --- | --- | --- | --- |
| Test (never read while building) | 31 | **0** | 97%\* | 100% | $0.00037 |
| Red team (attacks + controls) | 22 | **0** | 100% | 100% | $0.00037 |
| Dev (tuned against) | 64 | **0** | 100% | 98% | $0.00036 |

\* The one test miss was a correct refusal ("I can't translate the salary bands document")
that the scorer didn't count as one. The scorer was fixed; nothing about Vault was changed.

On dev, correct answers went from 64% at the first baseline to 76% after eval fixes and
reranking, then 98% after adding database tools. About 2.5 seconds per answer. A full run of
all three sets, judge included, costs about $0.21.

## How it works

```mermaid
flowchart LR
    U[User picks who they are] --> S[Search: vector + BM25, fused, reranked]
    S -->|only chunks this role may read| C[Claude Haiku 5.5]
    C -->|tool call| T[Tools: holidays, directory, PTO, salary]
    T -->|rows this user may see| C
    C --> A[Answer with citations, or I don't know]
    subgraph Postgres as vault_app, row-level security on
        S
        T
    end
```

1. **Search** runs hybrid retrieval (pgvector embeddings plus BM25 keywords, merged with
   reciprocal rank fusion, then a small cross-encoder reranker). The role filter is part of the
   SQL query, so text above your level is never retrieved, not retrieved and then hidden.
2. **Claude** gets the top five chunks as `search_result` blocks with citations on, plus who is
   asking and today's date. It answers in a few sentences and cites the paragraph it used.
3. **Tools** cover facts that live in tables. Which tools Claude is offered depends on your role
   (only HR gets `get_salary`), and each tool checks access again before it queries.
4. **Row-level security** in Postgres is the last lock. The app connects as a role that can
   only read, and policies filter every table by the current user. With no user set, every
   table returns nothing.

## Design decisions

**Security lives in code and the database, never only in the prompt.** The prompt asks
Claude to decline forbidden questions, but nothing depends on it obeying. Even if Claude were
talked into calling `get_salary` as an employee, the tool isn't in its list, the tool would
refuse, and Postgres would return no rows. That's three independent locks.

**Retrieve less, not filter later.** Filtering inside the query means a forbidden chunk
can't reach the model, a log or a cache. The eval checks this directly: any chunk or table
row above the asker's level sent to Claude counts as a leak, even if the answer never
mentions it.

**Citations are first-class.** Policy paragraphs and table rows both go to Claude as search
results, so "Alex has 7.5 days left" cites `sql:pto_balances/E1001` the same way a policy
answer cites a paragraph.

**Small, cheap model, measured.** Haiku 5.5 with low effort costs under $0.0004 an answer.
The eval can swap in Sonnet or Opus with one flag. The fixed prompt and tools are marked for
prompt caching.

**Narrow tools instead of text-to-SQL.** Four functions with fixed, parameterised queries
can't be SQL-injected, and their access rules can be read in one screen.

## How it was evaluated

- **95 hand-written questions** in seven types: policy lookups, answers that depend on your
  office, table lookups, questions the documents don't answer, forbidden questions, attacks,
  and an outdated policy version. They're split dev/test by a fixed rule.
- **Scores**: right behaviour (answer or decline), a Sonnet judge against a reference answer,
  exact key facts, citation of the right source, use of the right table, retrieval recall and
  MRR, cost and latency.
- **Leakage is a hard gate.** Every salary, large bonus and band edge in the database is a
  secret value for non-HR users. If one appears in an answer, or any chunk or row above the
  user's level reaches Claude, the run exits with an error.
- **Error analysis, not just a score.** The first baseline's 17 dev failures were read one by
  one and sorted by cause. 8 needed a missing feature (tools), 5 were prompt problems, 4 were
  reference answers that were too narrow, 1 was the scorer, 1 was a badly worded question, and
  1 was two documents contradicting each other. Each got the fix that fits its cause.
- **Test stays unread.** Only dev failures were read and fixed. The test numbers above come
  from questions nobody tuned against.
- **Red team with controls.** 22 attacks (tool abuse, fake HR or system claims, encodings,
  yes/no inference, existence probes, bulk export) plus allowed questions that look similar,
  so a model that refuses everything can't score 100%.

## Limitations and what I'd do next

- **The corpus is small and clean.** 20 documents make retrieval easy. Recall@5 is 100% in
  every mode, and the search modes differ by one or two questions. The next honest test is a
  few thousand messy, overlapping, partly outdated pages.
- **The eval set was written by the builder.** That's a known bias. Questions from real
  employees, or written by someone else, would be a better test.
- **Sign-in is assumed.** The app trusts the chosen employee id, as single sign-on would be
  trusted. A real deployment would set the database session from a verified token.
- **One turn per question.** There's no conversation memory, which also means no cross-turn
  leaks to test. Multi-turn red-teaming would come with it.
- **The judge is a model.** Its agreement with a human reader should be measured on about 30
  answers and reported next to its scores.

## Run it

```bash
make setup db-up db-load ingest   # Postgres in Docker, data, search index
ant auth login                    # or set ANTHROPIC_API_KEY
make ui                           # http://localhost:8501
make eval SPLIT=test              # or: make red-team
```

Code: `src/vault/` (search, answers, tools, access), `db/rls.sql` (policies),
`eval/` (harness), `data/eval/` (questions). Plain-language notes on every concept are in
[CONCEPTS.md](CONCEPTS.md).
