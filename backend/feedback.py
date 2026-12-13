def generate_feedback(
    similarity,
    reference_pitch,
    patient_pitch
):

    messages = []

    if similarity > 0.85:
        messages.append(
            "Excellent match with reference."
        )
    elif similarity > 0.70:
        messages.append(
            "Good match but needs improvement."
        )
    else:
        messages.append(
            "Try to follow the doctor's sample more closely."
        )

    pitch_diff = abs(
        reference_pitch -
        patient_pitch
    )

    if pitch_diff < 10:
        messages.append(
            "Pitch is close to reference."
        )
    else:
        messages.append(
            "Pitch differs from reference."
        )

    return messages
