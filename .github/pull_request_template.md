**IMPORTANT: Please do not create a Pull Request without creating an issue first.**

*Any change needs to be discussed before proceeding. Failure to do so may result in the rejection of the pull request.*

Please provide enough information so that others can review your pull request:

**Closing issues**

Put `closes #XXXX` in your comment to auto-close the issue that your PR fixes (if such).

**Testing**

If the change affects behavior, group it under short bold labels. Use bullets for setup and facts, and numbers for the tests and checks a reviewer may refer to:

**Setup**

- System: where you ran it
- Command: what you ran

**Test results**

1. Test or scenario: result, with a short table of status and key metrics (before and after for fixes and performance changes)

**Checks**

1. Scans and lint you ran before pushing (for example Bandit, ShellCheck, Trivy) and their result

**Not run**

- Anything you could not test, and why