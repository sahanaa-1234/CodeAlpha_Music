import glob
import pickle
import numpy as np
from music21 import converter, instrument, note, chord
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ===============================
# Load MIDI notes
# ===============================
notes = []

for file in glob.glob("midi_songs/*.mid"):
    midi = converter.parse(file)
    parts = instrument.partitionByInstrument(midi)
    elements = parts.parts[0].recurse()

    for element in elements:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

# 🔹 AUTO-FIX: duplicate notes if too small
if len(notes) < 20:
    notes = notes * 20   # repeat notes to create enough data

# Save notes
with open("notes.pkl", "wb") as f:
    pickle.dump(notes, f)

# ===============================
# Prepare sequences
# ===============================
unique_notes = sorted(set(notes))
note_to_int = {note: number for number, note in enumerate(unique_notes)}

sequence_length = 5
network_input = []
network_output = []

for i in range(len(notes) - sequence_length):
    network_input.append(
        [note_to_int[n] for n in notes[i:i + sequence_length]]
    )
    network_output.append(note_to_int[notes[i + sequence_length]])

network_input = np.reshape(
    network_input,
    (len(network_input), sequence_length, 1)
) / float(len(unique_notes))

network_output = to_categorical(network_output)

# ===============================
# Build LSTM Model
# ===============================
model = Sequential()
model.add(LSTM(128, return_sequences=True, input_shape=(sequence_length, 1)))
model.add(Dropout(0.3))
model.add(LSTM(128))
model.add(Dense(len(unique_notes), activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

# ===============================
# Train Model
# ===============================
model.fit(network_input, network_output, epochs=15, batch_size=32)

model.save("music_model.h5")
print("✅ Training complete and model saved")
