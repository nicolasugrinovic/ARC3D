   **Problem list.** The audit also writes `outputs/validation/audit_<tag>_problems.md`: every failing check per object,
   worst first, with its pattern and the usual fix, and `audit_<tag>_review.jpg`, the worst outlines in one sheet. Read
   these first and open the detailed reports only for what they point to. For an audit that stopped early,
   `astra problems --run <project> --audit <tag>` makes them from the reports it wrote.
