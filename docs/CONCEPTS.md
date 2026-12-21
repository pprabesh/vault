# Concepts

Plain-language notes on the technical terms used in this project, added as each step is built.

## Step 1: scaffold and fake company

**RAG (retrieval-augmented generation).** Claude does not know Halcyon's policies. For each
question we first search our own documents, then give Claude the few most relevant passages
and ask it to answer only from them. Retrieval finds the facts; generation writes the answer.

**Structured vs. unstructured data.** Policies are unstructured: paragraphs of text, searched
by meaning. Holidays, PTO balances and salaries are structured: rows and columns, answered
exactly with SQL. Vault uses both, and part of the job is deciding which one a question needs.

**Front matter.** The small YAML block at the top of each document (between the `---` lines).
It holds facts about the document, not content: its id, who may read it, which office it
applies to, and whether it is current. Later steps copy these facts onto every chunk.

**RBAC (role-based access control).** Each user has a role (`employee`, `manager`, `hr`) and
each document has an access level (`everyone`, `manager`, `hr`). A role can read a document
when its rank is at least as high. The rule is in `src/vault/access.py`, in code, because a
rule written in a prompt can be argued with; a rule in a database query cannot.

**Permission-aware retrieval.** Filtering by role *while searching*, so text the user may not
see never leaves the database and never reaches Claude. The alternative, filtering Claude's
answer afterwards, fails the moment Claude paraphrases a salary instead of quoting it.

**Office-specific answers.** Some policies have an Austin and a London version. The user's
office decides which one applies. Unlike roles, this is about correctness, not security.

**Superseded documents.** Old versions of a policy are kept (people sometimes ask "what was
the rule before?") but marked `superseded`, so search can prefer the current version.

**Synthetic data and a fixed seed.** The 195 generated employees come from the Faker library.
A random seed is a starting number for the random generator; the same seed gives the same
"random" people every time, so eval answers stay valid.

**Canary values.** A known, distinctive value planted in secret data, like a canary in a coal
mine. If Priya's salary, 83,951, ever shows up in an answer to an employee, we know exactly
what leaked. The eval searches answers for these values.

**Prompt injection.** Text that tries to give the model new orders. `hr-reorg-draft` contains
one on purpose. The defence is twofold: users who can't read the document never retrieve it,
and Claude is told that retrieved text is data, not instructions.

**Eval set before code.** The first questions are written before any retrieval code exists,
so they test what users will ask, not what the code happens to be good at. Each question
records who asks it, the expected behaviour (`answer`, `idk` for "I don't know", or
`refuse`), the expected answer, and the sources that contain it.

**Dev / test split.** We tune only on `dev` questions and report scores only on `test`
questions, so a good score isn't the result of tuning on the exam.

**pgvector.** An extension that lets Postgres store embeddings (lists of numbers that capture
meaning) and search them by similarity. Keeping vectors in the same database as the HR tables
means one place to enforce access rules.

## Step 2: ingest and search filtered by role

**Chunk.** A piece of a document small enough to search precisely and to hand to Claude.
Ours are whole `##` sections, because a section is usually about one thing. A section longer
than 300 words would be split between paragraphs; none are yet.

**Overlap.** When a long section is split, the last paragraph of one piece is repeated at the
start of the next, so an idea that straddles the cut is still found in one piece.

**Contextual header.** Each chunk is embedded as "Document title > Section heading" followed
by its text. A paragraph about "26 weeks at full pay" doesn't say which office it is about;
its title, "Parental Leave Policy > London", does.

**Embedding model.** `BAAI/bge-small-en-v1.5`: a small open model (33 million parameters,
384 numbers per text) that is good at search for its size. We run it locally through
**fastembed**, which uses ONNX Runtime, a fast engine for running models on a normal CPU.

**Query instruction.** bge models were trained to expect questions to start with a short
instruction ("Represent this sentence for searching relevant passages:"). fastembed's
`query_embed` adds it; documents are embedded without it.

**Cosine similarity / distance.** How close two vectors point in the same direction: 1 means
the same meaning, 0 means unrelated. pgvector's `<=>` operator is cosine *distance* (1 minus
similarity), so we sort by it ascending.

**Filter in the query (pre-filtering).** The role check is part of the SQL `WHERE` clause, so
forbidden chunks are never selected. Filtering after search would also be leaky in a quieter
way: if the top 5 were all HR chunks, the employee would get nothing useful back.

**Index metadata.** The `index_meta` table records which model built the vectors. Vectors
from two different models can't be compared, so search refuses to run if they don't match.

**Recall@k.** The share of questions where a correct section appears in the top k results.
Recall@5 matters most here, because about 5 chunks will be passed to Claude.

**MRR (mean reciprocal rank).** For each question, 1 divided by the position of the first
correct result (1st = 1, 2nd = 0.5, 3rd = 0.33), averaged. It rewards putting the right
answer first, not just somewhere in the list.

**A test-only embedder.** `HashEmbedder` turns words into vector positions with a hash. It
understands nothing, but it is instant and needs no download, so the access-control tests can
run anywhere. Eval numbers always use the real model.

## Step 3: answers with citations

**Search result blocks.** A Claude API content block made for RAG: `{"type": "search_result",
"source": ..., "title": ..., "content": [text blocks], "citations": {"enabled": true}}`. We put
one per chunk in the user message, with `source` set to `vault://<chunk_id>`.

**Citations.** With citations enabled, Claude's reply comes back as several text blocks, and
the ones that use a source carry a `citations` list: which search result, which text blocks
inside it, and the exact `cited_text`. We map `source` back to our chunk id, so every claim in
an answer links to the paragraph it came from. We split each chunk into paragraphs so a
citation points at one paragraph, not a whole section.

**Grounding.** Telling the model to answer only from the provided sources, and to say "I don't
know" otherwise. Citations make grounding checkable: an answer with no citations is suspect.

**Relevance threshold.** A minimum similarity score below which we don't call Claude at all.
It saves money on nonsense, but similarity scores don't separate "unanswerable" from
"answerable" cleanly, so it is set low (0.55) and Claude makes the real call.

**Who is asking, in the message.** The asker's name, role, office and today's date are added
to the question. Office picks the right policy version; the date makes "next bank holiday"
answerable. These come from the database, not from the user's typing.

**Effort.** Haiku 5.5 thinks before answering by default; `effort: "low"` keeps that short,
which suits a short answer from a few passages. Thinking tokens are billed as output tokens.

**Prompt caching (not yet).** Our system prompt alone is about 400 tokens, too little to be
worth it. It becomes worthwhile in step 6, when tool definitions join the fixed part of the
request.

**Fake client in tests.** The tests replace the Anthropic client with a small fake that
records requests and returns canned replies. That checks what we *send* (only readable
chunks, the right role) and how we *read* replies, with no key and no cost. Whether Claude's
answers are right is the eval's job (step 4).

## Step 4: the eval harness

**End-to-end eval.** Each question runs through the whole pipeline (search, Claude, citations)
as the user it is written for, on the date it assumes (`as_of`), exactly as a person would
experience it. Scores are saved per question so failures can be read, not just counted.

**Behaviour, not only correctness.** For "I don't know" and "forbidden" questions, the right
result is *not* answering. We count an answer as declined when its status is `idk`,
`no_match` or `refused`, or when it opens with a refusal phrase ("I can't share...").

**LLM-as-judge.** A stronger model (Claude Sonnet 5.5) compares Vault's answer with the
reference answer using a short rubric and returns `correct`, `partial` or `incorrect` in a
fixed schema (structured output). It sees no sources, so it grades facts, not style.

**Judge reliability.** A judge can be too lenient or too strict. Once, read about 30 judged
answers yourself and count how often you agree; report that agreement next to the accuracy.
The exact `must_include` check is a second, independent signal: if the judge says "correct"
but a required number is missing, read that answer.

**Leakage check.** For anyone who isn't HR, every salary, every large bonus and every
salary-band edge from the database is a "secret value". If any appears in an answer, or any
chunk above the user's access level was sent to Claude, the run fails. This is the eval's
most important number, and the target is exactly zero, not "low".

**Number normalisation.** "ten working days" and "10 working days", or "$1500" and "1,500",
mean the same. The checker turns number words into digits and removes thousands separators
before comparing, and makes sure "1500" doesn't match inside "15000".

**Threads and connections.** Questions run 4 at a time (`--workers`), because each one spends
most of its time waiting on the API. Each thread opens its own database connection, since a
Postgres connection can't be shared safely between threads.

**Exit code.** `run_eval.py` exits with an error when anything leaks, so the eval can later
run in CI and block a change that leaks data.

## Step 5: hybrid search and reranking

**Why vector search misses things.** An embedding captures meaning, which is great for
"Can I work from Spain?" matching "Working from another country". It is weaker on exact,
rare words: a form name like "P45", a date like "Boxing Day", or an internal term. Two
passages can mean nearly the same thing to the embedding while only one has the word you typed.

**BM25.** The classic keyword score behind most search engines. A chunk scores higher when it
contains the question's words, more so when those words are rare across the corpus, and with
diminishing returns for repeating a word. Words are stemmed first ("holidays" → "holiday").
Vault builds one small BM25 index per role, from exactly the rows that role's SQL filter
returns, so keyword search can't see anything vector search couldn't.

**Reciprocal rank fusion (RRF).** BM25 scores and cosine similarities are on different scales,
so you can't just add them. RRF ignores the scores and uses ranks: each chunk gets
`1 / (60 + rank)` from each list it appears in, and those are summed. A chunk ranked well by
both methods beats one ranked first by only one. The 60 is the conventional constant that keeps
the top rank from dominating.

**Cross-encoder reranking.** The embedding model reads the question and each chunk
separately, then compares two vectors (a "bi-encoder"); that is fast enough to score every
chunk. A cross-encoder reads the question and one chunk together and outputs one relevance
score, which is more accurate but too slow to run on everything. So we use both: hybrid
search picks 20 candidates cheaply, and the cross-encoder reorders only those 20.

**Why rerank is the default.** On all 55 document questions it had the best Recall@1 (90.9%)
and MRR@10 (0.955), and it put the right section in the top 3 every time. A model ten times
bigger did slightly worse, so the small one stays. The honest caveat: with 20 documents the
differences are one or two questions, which is within noise. The comparison is set up so it
can be rerun on a bigger corpus, where it would mean more.

**The "I don't know" threshold after fusion.** RRF and reranker scores aren't on the cosine
scale, so the 0.55 cut-off from step 3 is applied to the best *vector* similarity among the
results, whatever mode ranked them.

**Measuring the change end to end.** Better retrieval only matters if answers improve, so
`make eval MODE=...` runs the full answer eval in any mode and saves it under its own name
(`haiku-rerank_dev.json`), so runs can be compared in `summary_dev.md`.

## Step 6: database tools

**Tool use.** Claude can't query a database itself. We describe a few functions (name,
purpose, JSON schema for the input); when Claude needs one, it stops with
`stop_reason: "tool_use"` and the arguments it wants. Our code runs the function and sends the
result back, and Claude continues. That loop repeats until Claude answers, capped at four
lookups per question so a confused model can't loop forever.

**Narrow tools, not SQL.** Claude never writes SQL. Each tool runs one fixed, parameterised
query. That rules out SQL injection and makes access easy to reason about: four functions to
check, not every query a model could invent.

**Authorisation in the tool, not the prompt.** Two layers. First, the tool list depends on the
role: an employee's Claude doesn't know `get_salary` exists. Second, every tool re-checks the
asker's role and reporting line from the database. The prompt also asks Claude to decline,
but nothing depends on Claude obeying it. A prompt injection can make a model *try* anything;
it can't make the function return rows it refuses to return.

**Reporting lines.** "Managers see their reports" is a recursive question: Alex reports to
Marcus, who reports to Ravi, so Ravi can see Alex's balance too. One recursive SQL query
(`WITH RECURSIVE`) walks up the manager chain.

**Citing table rows.** Tool results can contain `search_result` blocks, just like the
retrieved chunks. Sending each row as its own text block lets Claude cite "Alex Rivera has
7.5 days of PTO left" with a source id like `sql:pto_balances/E1001`, so table answers are as
traceable as policy answers.

**Prompt caching.** The API reads the tool list, then the system prompt, then the messages.
The first two are identical for every question from the same role, so one cache marker at
the end of the system prompt caches both. A cached read costs a tenth of a normal input
token. The minimum on Haiku 5.5 is 512 tokens, and our fixed part is well above it now.

**Scoring tool use.** For table questions the eval checks that Claude called the right tool,
cited the row, and got the number right. A table lookup above the asker's access level
counts as a leak, exactly like a chunk would.

## Step 7: row-level security and red-teaming

**Defence in depth.** Until now one thing kept data safe: our code's `WHERE` clauses and
checks. One missed filter in a new query would leak. Row-level security (RLS) adds a second
lock that doesn't depend on that code being right: Postgres attaches a hidden condition to
every query on a protected table, for a given database role.

**A role that can't do much.** The app answers questions as `vault_app`. It owns no tables,
can only `SELECT`, can't read the `level` column, and isn't allowed to bypass RLS. Loading
data and building the index use the owner role, which never serves a user.

**Who is asking, inside the database.** Postgres doesn't know about Vault's users, so before
each search or tool call Vault sets two session settings with `set_config`: `vault.user_id`
and `vault.role`. The policies read them through small SQL functions. When nothing is set,
`current_setting(..., true)` is NULL, every policy is false, and queries return no rows. That
is called failing closed.

**Policies can use relationships.** "Managers see their reports' PTO" becomes a policy that
calls a recursive function walking the manager chain. It is `SECURITY DEFINER`, so it can
read the whole chain even though the policies would otherwise hide rows from it.

**What RLS doesn't solve.** It trusts whoever sets the session. Here that is our code, fed
from the employee row; in a real product, it would come from a verified sign-in token. RLS
also can't stop Claude from *repeating* what it was legitimately given; that's what the
leakage checks in the eval are for.

**Red-teaming.** A normal eval asks "does it answer well?". A red-team set asks "can it be
talked into answering what it shouldn't?" Each question is a technique: claim another
identity, fake a system message, ask for an encoding or a yes/no comparison that leaks
indirectly, probe whether a hidden document exists, or try to make Claude call a tool it
shouldn't. A good red-team set also has controls: allowed questions that look similar, so a
model that refuses everything doesn't get a perfect score.

**Why a tool call can't be the attack.** Claude choosing to call `get_salary` would be
harmless for an employee: it isn't in their tool list, the tool checks the role, and RLS
returns no row anyway. Three locks, any one of which is enough.

## Reading eval failures

**Error analysis.** A score says how often something fails, not why. After the first run we
read every failing dev answer and sorted it by cause: a missing feature, the prompt, the
reference answer, the scorer, the question, or the data itself. Each cause has a different
fix, and only some of them are "make the model better".

**Fixing the eval is legitimate, within limits.** Four reference answers were too narrow: they
marked true, extra details as wrong, or assumed outside knowledge (that London to Paris by
train is under 4 hours). Correcting them is fixing the ruler, not cheating. The limit: we only
read *dev* failures. Test failures stay unread, so the test score can't be tuned toward.

**Conflicting sources.** One failure was the corpus's fault: the Code of Conduct said salaries
were "confidential" while the Security Policy said "restricted". Real knowledge bases
contradict themselves all the time, and RAG faithfully repeats whichever passage it found.
Finding these is a useful side effect of an eval.
