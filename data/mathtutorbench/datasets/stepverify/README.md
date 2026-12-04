---
language:
- en
size_categories:
- 1K<n<10K
---

[arxiv.org/abs/2407.09136](https://arxiv.org/pdf/2407.09136)

Stepwise Verification and Remediation of Student Reasoning Errors with Large Language Model Tutors

Abstract: Large language models (LLMs) present an opportunity to scale high-quality personalized education to all. A promising approach towards this means is to build dialog tutoring models that scaffold students' problem-solving. However, even though existing LLMs perform well in solving reasoning questions, they struggle to precisely detect student's errors and tailor their feedback to these errors. Inspired by real-world teaching practice where teachers identify student errors and customize their response based on them, we focus on verifying student solutions and show how grounding to such verification improves the overall quality of tutor response generation. We collect a dataset of 1K stepwise math reasoning chains with the first error step annotated by teachers. We show empirically that finding the mistake in a student solution is challenging for current models. We propose and evaluate several verifiers for detecting these errors. Using both automatic and human evaluation we show that the student solution verifiers steer the generation model towards highly targeted responses to student errors which are more often correct with less hallucinations compared to existing baselines.

The dataset is annotated by teachers and contains 1k student solutions and their stepwise reasoning chains in the domain of multi-step math problem-solving.

The structure of the dataset is:
- *problem*: Question student is solving.
- *topic*: Short lesson topic description.
- *reference_solution*: Solution to the problem.
- *student_incorrect_solution*: Student incorrect solution.
- *incorrect_index*: Index of the incorrect step in the incorrect student solution.
- *incorrect_step*: The first step with a student mistake as annotated by a teacher.
- *error_category*: Category of the error.
- *error_description*: Description of the error annotated by a teacher. 
- *dialog_history*: Dialogue between teacher and student. The student explains their solution as a part of their response.
- *student_correct_response*: Correct student solution augmented by prompting the model to rephrase a reference solution.