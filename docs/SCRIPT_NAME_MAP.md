# Old script numbers to new names

The scripts were numbered while the project ran, to keep their order
straight. The numbers are gone now. If you are reading the thesis or an
older note that cites a number, this is the translation.

| was | is now | folder |
|---|---|---|
| `03_clean_data.py` | `clean_data.py` | `pipeline/` |
| `03_extract_pdfs.py` | `extract_pdfs.py` | `pipeline/` |
| `04_build_training_set.py` | `build_training_set.py` | `pipeline/` |
| `04_ocr_scanned_pdfs.py` | `ocr_scanned_pdfs.py` | `pipeline/` |
| `11_cleanup_english_pdfs.py` | `cleanup_english_pdfs.py` | `pipeline/` |
| `13_find_duplicate_books.py` | `find_duplicate_books.py` | `pipeline/` |
| `13b_full_duplicate_scan.py` | `full_duplicate_scan.py` | `pipeline/` |
| `13c_reorganize_and_clean.py` | `reorganize_and_clean.py` | `pipeline/` |
| `13d_validate_pdfs.py` | `validate_pdfs.py` | `pipeline/` |
| `13e_detect_language_telegram.py` | `detect_language_telegram.py` | `pipeline/` |
| `14_clean_amharic_ocr.py` | `clean_amharic_ocr.py` | `pipeline/` |
| `15_clean_left_files.py` | `clean_left_files.py` | `pipeline/` |
| `16_extract_telegram_pdfs.py` | `extract_telegram_pdfs.py` | `pipeline/` |
| `17_extract_text.py` | `extract_text.py` | `pipeline/` |
| `17b_extract_docx.py` | `extract_docx.py` | `pipeline/` |
| `18_clean_text.py` | `clean_text.py` | `pipeline/` |
| `18_extract_english_text.py` | `extract_english_text.py` | `pipeline/` |
| `19_identify_language.py` | `identify_language.py` | `pipeline/` |
| `19_translate_educational_books.py` | `translate_educational_books.py` | `pipeline/` |
| `19a_extract_educational_books.py` | `extract_educational_books_stage_a.py` | `pipeline/` |
| `19b_translate_educational_books.py` | `translate_educational_books_stage_b.py` | `pipeline/` |
| `20_correct_ocr.py` | `correct_ocr.py` | `pipeline/` |
| `21_pipeline_extract_correct.py` | `pipeline_extract_correct.py` | `pipeline/` |
| `22_clean_ocr_corpus.py` | `clean_ocr_corpus.py` | `pipeline/` |
| `23_dedup_corpus.py` | `dedup_corpus.py` | `pipeline/` |
| `24_clean_tigrinya_corpus.py` | `clean_tigrinya_books_ocr.py` | `pipeline/` |
| `24_dedup_tigrinya_corpus.py` | `dedup_tigrinya_corpus.py` | `pipeline/` |
| `25_clean_tigrinya_corpus.py` | `clean_tigrinya_corpus.py` | `pipeline/` |
| `26_deep_clean_ocr.py` | `deep_clean_ocr.py` | `pipeline/` |
| `27_stage2_clean.py` | `stage2_clean.py` | `pipeline/` |
| `28_clean_tigrinya_bible.py` | `clean_tigrinya_bible.py` | `pipeline/` |
| `29_clean_amharic_quran.py` | `clean_amharic_quran.py` | `pipeline/` |
| `30_translate_quran_nllb.py` | `translate_quran_nllb.py` | `pipeline/` |
| `31_translate_docx_nllb.py` | `translate_docx_nllb.py` | `pipeline/` |
| `32_repair_repetitions.py` | `repair_repetitions.py` | `pipeline/` |
| `33_translate_citg_magazine.py` | `translate_citg_magazine.py` | `pipeline/` |
| `34_translate_amharic_sft_nllb.py` | `translate_amharic_sft_nllb.py` | `sft/` |
| `35_generate_grounded_sft_gemini.py` | `generate_grounded_sft_gemini.py` | `sft/` |
| `36_translate_multi_source_pretraining.py` | `translate_multi_source_pretraining.py` | `pipeline/` |
| `37_clean_amharic_corpus_lid.py` | `clean_amharic_corpus_lid.py` | `pipeline/` |
| `37_extract_clean_translate_chilot.py` | `extract_clean_translate_chilot.py` | `pipeline/` |
| `38_consolidate_datasets.py` | `consolidate_datasets.py` | `pipeline/` |
| `38_extract_haddas_eritra.py` | `extract_haddas_eritra.py` | `pipeline/` |
| `39_prep_educational_books_training.py` | `prep_educational_books_training.py` | `pipeline/` |
| `39_translate_tigray_genocide_reports.py` | `translate_tigray_genocide_reports.py` | `pipeline/` |
| `40_clean_hplt_tigrinya.py` | `clean_hplt_tigrinya.py` | `pipeline/` |
| `40_clean_tigray_genocide_corpus.py` | `clean_tigray_genocide_corpus.py` | `pipeline/` |
| `41_split_for_manual_cleaning.py` | `split_for_manual_cleaning.py` | `pipeline/` |
| `42_consolidate_training_data.py` | `consolidate_training_data.py` | `pipeline/` |
| `42_merge_cleaned_chunks.py` | `merge_cleaned_chunks.py` | `pipeline/` |
| `44_prep_bbc_amharic_synthetic_training.py` | `prep_bbc_amharic_synthetic_training.py` | `pipeline/` |
| `45_prep_mmlu_pro_training.py` | `prep_mmlu_pro_training.py` | `pipeline/` |
| `46_clean_hplt_second_pass.py` | `clean_hplt_second_pass.py` | `pipeline/` |
| `48_run_claude_llm_assist.py` | `run_claude_llm_assist.py` | `pipeline/` |
| `48_server_ollama_llm_assist.py` | `server_ollama_llm_assist.py` | `pipeline/` |
| `49_clean_wikipedia_english.py` | `clean_wikipedia_english.py` | `pipeline/` |
| `50_convert_various_to_jsonl.py` | `convert_various_to_jsonl.py` | `pipeline/` |
| `50_reconstruct_paragraphs.py` | `reconstruct_paragraphs.py` | `pipeline/` |
| `51_filter_parallel_tsv.py` | `filter_parallel_tsv.py` | `pipeline/` |
| `51_identify_llm_candidates.py` | `identify_llm_candidates.py` | `pipeline/` |
| `52_clean_news_tigrinya.py` | `clean_news_tigrinya.py` | `pipeline/` |
| `52_prepare_llm_assist_multi.py` | `prepare_llm_assist_multi.py` | `pipeline/` |
| `53_clean_open_textbooks.py` | `clean_open_textbooks.py` | `pipeline/` |
| `53_llm_assist_quality_report.py` | `llm_assist_quality_report.py` | `pipeline/` |
| `54_clean_gutenberg_tigrinya.py` | `clean_gutenberg_tigrinya.py` | `pipeline/` |
| `54_process_translations.py` | `process_translations.py` | `pipeline/` |
| `55_generate_sft.py` | `generate_sft.py` | `sft/` |
| `55_reclean_open_textbooks.py` | `reclean_open_textbooks.py` | `pipeline/` |
| `56_merge_and_fix_sft.py` | `merge_and_fix_sft.py` | `sft/` |
| `56_merge_and_fix_sft.py` | `merge_and_fix_sft.py` | `sft/` |
| `57_build_correction_sft.py` | `build_correction_sft.py` | `sft/` |
| `58_generate_group_e.py` | `generate_group_e.py` | `pipeline/` |
| `58_generate_group_e.py` | `generate_group_e.py` | `pipeline/` |
| `59_generate_mcq_explanations.py` | `generate_mcq_explanations.py` | `sft/` |
| `60_tokenizer_benchmark.py` | `tokenizer_benchmark.py` | `evaluation/` |
| `61_run_cpt.py` | `run_cpt.py` | `training/` |
| `62_baseline_perplexity.py` | `baseline_perplexity.py` | `evaluation/` |
| `63_train_amharic_detector.py` | `train_amharic_detector.py` | `pipeline/` |
| `64_tokenizer_and_template_check.py` | `tokenizer_and_template_check.py` | `training/` |
| `65_run_sft.py` | `run_sft.py` | `sft/` |
| `65_run_sft_ABLATION.py` | `run_sft_ABLATION.py` | `evaluation/` |
| `65_run_sft.py` | `run_sft.py` | `sft/` |
| `66_export_gguf.py` | `export_gguf.py` | `quantization/` |
| `67_clean_tigray_genocide.py` | `clean_tigray_genocide.py` | `pipeline/` |
| `68_filter_educational_books.py` | `filter_educational_books.py` | `pipeline/` |
| `69_filter_gutenberg_tigrinya.py` | `filter_gutenberg_tigrinya.py` | `pipeline/` |
| `70_make_thesis_figures.py` | `make_thesis_figures.py` | `figures/` |
| `71_eval_cpt_stage1.py` | `eval_cpt_stage1.py` | `evaluation/` |
| `72_dump_val_split.py` | `dump_val_split.py` | `evaluation/` |
| `73_split_mcq_eval.py` | `split_mcq_eval.py` | `evaluation/` |
| `74_split_qa_eval.py` | `split_qa_eval.py` | `evaluation/` |
| `75_split_group_d.py` | `split_group_d.py` | `evaluation/` |
| `76_audit_corpus_quality.py` | `audit_corpus_quality.py` | `pipeline/` |
| `77_build_stage2_corpus.py` | `build_stage2_corpus.py` | `pipeline/` |
| `78_eval_mcq_accuracy.py` | `eval_mcq_accuracy.py` | `evaluation/` |
| `78b_eval_mcq_likelihood.py` | `eval_mcq_likelihood.py` | `evaluation/` |
| `79_cpu_benchmark.py` | `cpu_benchmark.py` | `deployment/` |
| `80_ablation.py` | `ablation.py` | `evaluation/` |
| `81_build_docx.py` | `build_docx.py` | `pipeline/` |
| `83_compare_training_args.py` | `compare_training_args.py` | `training/` |

## Numbered names you may still see

A few numbered filenames survive in the documentation. They are not an
oversight: they refer to scripts that are **not published in this repository**,
so there was nothing to rename.

- The download and scraping scripts, listed in `_excluded_collectors.txt`.
  For every source, the Hugging Face dataset repository provides the
  collection script instead.
- `87_apply_16gb_result.py` and `75_assemble_thesis.py`, mentioned in
  `../deployment/DEPLOY_RUNBOOK.md`. These were thesis-assembly helpers, not
  part of the released pipeline.

## Two names that could not be kept

Stripping the numbers made two pairs collide, so they were named for what they
actually do:

| was | is now | why |
|---|---|---|
| `24_clean_tigrinya_corpus.py` | `clean_tigrinya_books_ocr.py` | The multi-stage cleaner for OCR-extracted books |
| `25_clean_tigrinya_corpus.py` | `clean_tigrinya_corpus.py` | The five-stage corpus cleaner that mirrors the Amharic one |
| `19a_extract_educational_books.py` | `extract_educational_books_stage_a.py` | Stage A: extraction, run in its own process |
| `19b_translate_educational_books.py` | `translate_educational_books_stage_b.py` | Stage B: translation, run afterwards in a fresh process |
