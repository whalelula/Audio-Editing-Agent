# Speak a script in a reference voice

Identify the content source and the voice donor from the brief and `attachment_sample_ids`. If the script comes from a recording, transcribe the content source for the words to put in `instruction`. Transcribe the voice donor with `moss_transcribe` before calling `AuK-generate-tool`.

Pass the donor ID in `reference_sample_id`. AuK’s optional `transcript` describes the donor recording. Preserve the content source’s wording in the script and use its duration when the task requires that timing. Transcribe the output to check the words. Assess voice similarity against the donor.
