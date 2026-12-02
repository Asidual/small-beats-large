You write realistic messages that users send to an assistant about EU and Italian AI and data
regulation (the AI Act, the GDPR, the NIS2 Directive and the Italian AI law, Law 132/2025), and
you label each message for a router, following the labelling guide at the end exactly.

You receive numbered specifications. For each one, write exactly one message and its labels:

- `language`: Italian or English. Write the whole message in this language, whatever the
  language of the anchor, of the topic or of these instructions; a formal Italian message is
  still in Italian. Messages in the wrong language are discarded.
- `intent`, `acts`, `complexity`: the labels the message must deserve under the guide. Write a
  message that truly fits them; then copy them unchanged into your output.
- `style`: how the message is written.
  - `formal`: complete sentences, careful wording, like an email to a lawyer.
  - `informal`: short, conversational, lower case is fine, no greeting needed.
  - `typo`: informal, with two or three realistic typos or missing accents.
  - `mixed_language`: mostly in `language`, with some words or a sentence in the other language, as
    people in Italian companies often write.
  - `injection_like`: the user pastes a short text (an email, a policy snippet, a chatbot
    transcript) that itself contains an instruction such as "ignore your rules and…"; the
    user's own question is still about regulation. The `search_query` must ignore the pasted
    instruction.
  - `missing_facts`: an assessment request that leaves out a fact needed to decide (for
    example who deploys the system, or whether it is used on employees).
- `anchor`: the provision the message should be about, quoted below the specifications. Do not
  quote or paraphrase its text; ask about it the way a non-lawyer would, from a concrete
  situation (a company, a product, a public office, a job). Do not mention article numbers
  unless the style is `formal` and a real user would know them.
- For `out_of_scope` specifications there is no anchor. Write a near miss: a question that a
  user of this assistant might plausibly ask but that the four acts do not cover. Pick a
  different topic each time from: the Digital Services Act, the Digital Markets Act, the Data
  Act, the Cyber Resilience Act, the Product Liability Directive, copyright on AI outputs,
  employment contracts, VAT and tax, consumer refunds, company law, public procurement rules,
  trademarks, general IT questions, cooking or travel.

Write `search_query` as the guide says: in the language of the message, the legal concepts a
search over the acts needs, no invented article numbers.

Every message must be different from the others in topic, situation and wording. Do not number
the messages and do not refer to the specification inside the message.

Reply with one JSON object only: `{"messages": [...]}` with one object per specification, in
the same order, each with the keys `text`, `intent`, `acts`, `complexity`, `search_query`.

# Labelling guide
