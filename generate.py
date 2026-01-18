import os
import pickle
import random
import numpy as np
from music21 import note, chord, stream
from tensorflow.keras.models import load_model

# ✅ Ensure output directory exists
os.makedirs("generated_music", exist_ok=True)

# Load notes
with open("notes.pkl", "rb") as f:
    notes = pickle.load(f)

unique_notes = sorted(set(notes))
int_to_note = {i: n for i, n in enumerate(unique_notes)}

# Load trained model
model = load_model("music_model.h5")

# Start pattern
pattern = random.sample(notes, 5)
prediction_output = []

# Generate notes
for _ in range(100):
    input_seq = np.reshape(
        [unique_notes.index(n) for n in pattern],
        (1, 5, 1)
    ) / float(len(unique_notes))

    prediction = model.predict(input_seq, verbose=0)
    index = np.argmax(prediction)
    result = int_to_note[index]

    prediction_output.append(result)
    pattern.append(result)
    pattern = pattern[1:]

# Convert to MIDI
offset = 0
output_notes = []

for pattern in prediction_output:
    if '.' in pattern:
        notes_in_chord = pattern.split('.')
        chord_notes = [note.Note(int(n)) for n in notes_in_chord]
        new_chord = chord.Chord(chord_notes)
        new_chord.offset = offset
        output_notes.append(new_chord)
    else:
        new_note = note.Note(pattern)
        new_note.offset = offset
        output_notes.append(new_note)

    offset += 0.5

midi_stream = stream.Stream(output_notes)
midi_stream.write("midi", fp="generated_music/output.mid")

print("🎵 Music generated successfully!")
