# Arabic Handwritten Character Recognition and Retrieval

An end-to-end deep learning project for recognizing Arabic handwritten characters and retrieving visually similar samples from a gallery. The project compares a CNN trained from scratch against transfer learning, then improves similarity search with metric learning.

## Highlights

- Built a full Arabic handwritten character pipeline for `28` classes.
- Compared `CNN from scratch` vs `EfficientNet-B1 transfer learning`.
- Added `embedding-based image retrieval` using cosine similarity.
- Improved retrieval quality with `Triplet Loss` metric learning.
- Added `t-SNE`, `Grad-CAM`, and a `Gradio` demo for explainability and presentation.

## Final Results

### Classification

- `Transfer Learning (EfficientNet-B1)`
  - Test Accuracy: `70.3%`
  - Test Macro F1: `65.4%`

- `CNN From Scratch`
  - Kept as a baseline and performed significantly worse than transfer learning.

### Retrieval

- `Base Embeddings`
  - Top-1 Retrieval Accuracy: `55.4%`
  - Top-5 Retrieval Accuracy: `85.1%`

- `Metric Learning Embeddings`
  - Top-1 Retrieval Accuracy: `63.4%`
  - Top-5 Retrieval Accuracy: `91.1%`

Metric learning improved retrieval over the base embedding setup, especially for Top-5 search.

## Project Pipeline

1. Load and split the Arabic handwritten character dataset.
2. Train a custom CNN from scratch as a baseline.
3. Fine-tune a pretrained `EfficientNet-B1` classifier.
4. Extract embeddings and perform similarity search with cosine similarity.
5. Train an embedding model with `Triplet Loss`.
6. Compare retrieval quality before and after metric learning.
7. Visualize learned representations with `t-SNE`.
8. Explain predictions with `Grad-CAM`.
9. Build a `Gradio` demo for interactive testing.

## Tech Stack

- Python
- PyTorch
- Torchvision
- scikit-learn
- Matplotlib
- PIL
- Gradio

## Notebook

The full implementation and outputs are included in:

- [arabic_handwritten_character_project.ipynb](./arabic_handwritten_character_project.ipynb)

## Visual Results

### Transfer Learning Curves

![Transfer Training Curves](./assets/transfer_training_curves.png)

### Retrieval Before vs After Metric Learning

![Retrieval Comparison Bar Chart](./assets/retrieval_comparison_bar.png)

![Retrieval Before and After Metric Learning](./assets/retrieval_before_after.png)

### t-SNE Embedding Visualization

![t-SNE Before and After Metric Learning](./assets/tsne_before_after.png)

### Grad-CAM Explainability

![Grad-CAM Example](./assets/gradcam_example.png)

## Demo

The notebook includes a `Gradio` demo where a user can:

- upload a handwritten character image,
- get the predicted class,
- and view the top-5 most similar retrieved samples.

The demo worked best on dataset-style images with the same visual format as the training data.

## Key Takeaways

- Transfer learning clearly outperformed training from scratch on this task.
- Metric learning improved retrieval quality beyond standard classifier embeddings.
- Explainability and visualization tools made the model behavior easier to interpret.
- The project combines classification, similarity search, metric learning, and interactive deployment in one workflow.

## Limitations

- Real-world phone photos on paper are harder than dataset-style inputs because of domain shift.
- Label display in the original notebook may require a final verified mapping between class indices and Arabic letter names.
- The scratch CNN serves mainly as a baseline and was not the strongest model for deployment.

## Future Improvements

- Add a verified index-to-Arabic-letter mapping in the final interface.
- Improve preprocessing for real handwritten photos on paper.
- Export the notebook logic into modular Python files for cleaner production structure.
- Deploy the Gradio app to Hugging Face Spaces.

## Author

Osama Ali Naji  
GitHub: [Osama12145](https://github.com/Osama12145)

