# Author review before journal submission

**Manuscript**  ·  *Do graph messages improve finite-frame random access between paired devices?*

The PDF and Word files contain the same paper. Edit one version and carry any revisions into the other before sending it out. The LaTeX archive includes the four vector figures and an inline bibliography. Use XeLaTeX or Tectonic with `manuscript.tex` as the main file.

## Decisions for the authors

1. **Confirm authorship and contact details.** The draft uses Manthan J Mittal from the 2024 dissertation. It credits Nikolaos Thomos as the dissertation supervisor. Confirm the contributors, author order and acknowledgements. Supply the corresponding author's email and the appropriate affiliation for this research. The draft makes no claim of current University of Essex affiliation.
2. **Choose the journal and review format.** Apply its article type, page limit, reference style and anonymity requirements. For anonymous review, check the byline, running header, properties of each file, dissertation citation, acknowledgements, repository links and supplementary material.
3. **Review the declarations.** Add accurate funding, competing interest and contributor statements as required. Check the disclosure of AI-assisted drafting, coding, numerical checks and figure preparation against the journal's policy. Verify the manuscript, code and references before accepting responsibility for them.
4. **Describe previous versions.** The paper cites the 2024 MSc dissertation. Check whether the revised dissertation, notebooks or any manuscript versions are publicly accessible. Give the editor the relevant links and describe what changed. The matched network control, the inference-time graph perturbation and the independent queue validation address different questions from the earlier project.
5. **Review data sharing.** The replication archive is local. It includes the simulator, checkpoints and counts, along with a list of checksums. Confirm the right to share the contents and choose a licence and repository. The original master seed is also the student number printed on the dissertation. Check this identifier before public or anonymous release. Changing the seed in the code alone would break reproducibility. Supply the final data link or identifier in the availability statement when one exists.

## Claims to preserve during revision

The observed advantage over the matched network is small and both paired intervals include zero. Neither superiority nor equivalence follows from these results. The follow-up evaluates six existing fits on new simulations. It does not test the variability of a new set of training runs.

The queue comparison uses a fixed six-frame deadline throughout. It measures how many arrivals had reached their peer at each age, including failures in the denominator. Calling the first point a separate one-frame deadline experiment would misdescribe the simulation.

The original experiment configuration identifies a primary comparison. It cannot establish that the study was preregistered. Keep the additional panels and inference-time permutation clearly labelled as follow-up analyses.

## Local checks completed

All eight simulator tests passed in an extracted copy of the replication archive. The stored estimate tables and four PNG figures regenerated exactly. The LaTeX source archive compiled independently with matching manuscript text. Both the PDF and the locally rendered Word document had 13 pages. Word pagination can vary with installed fonts.

