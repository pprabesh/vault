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
