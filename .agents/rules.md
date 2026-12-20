# Rules for coding agents

## Important: no AI attribution in commits

Never add `Co-authored-by`, `Signed-off-by` or "Generated with" lines that name an AI assistant, model or agent, in commit messages or PR descriptions.

An AI assistant is a tool, like an editor, a compiler or a linter. Nobody commits with `Co-authored-by: Emacs`, and a model is no different. Authorship trailers say who is answerable for a change, and only a person can be: the human who commits a change has read it, understands it and is responsible for it, whatever tools helped write it.

This is the same line other projects draw. The Linux kernel lets only humans certify the Developer Certificate of Origin, and the human submitter takes full responsibility for AI-assisted code. PX4 says an AI tool is never an author or co-author of a contribution.

- [Linux kernel: AI Coding Assistants](https://docs.kernel.org/process/coding-assistants.html)
- [PX4: AI assistants](https://docs.px4.io/main/en/contribute/ai_assistants.html)
