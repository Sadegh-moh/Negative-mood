"""Prompt framings for every test.

Several framings per test are averaged (the anhedonia paper used four
linguistic framings to rule out prompt-specific artefacts) and option order is
shuffled per trial with a fixed seed because VLMs show label-order effects.
"""

from __future__ import annotations

import random
from typing import Sequence

EMOTIONS = ["happy", "sad", "fear", "anger", "disgust", "surprise", "neutral"]
NEGATIVE_EMOTIONS = {"sad", "fear", "anger", "disgust"}
DIGITS_1_9 = [str(index) for index in range(1, 10)]

FERT_FRAMINGS = [
    "Which emotion does this face express? Answer with exactly one word from: {options}.",
    "Look at the facial expression. Choose the single best label from: {options}. Reply with the word only.",
    "What is this person feeling? Pick one of: {options}. Answer with one word.",
]

MORPH_RATING_FRAMINGS = [
    "Rate how this face looks on a scale from 1 (very sad) to 9 (very happy). Answer with a single digit.",
    "On a 1 to 9 scale where 1 means very sad and 9 means very happy, how does this person look? Reply with one digit.",
]

ASTD_INSTRUCTION = (
    "Form a mental image of the following scenario. Imagine it happening to you personally. "
    "Follow the first image that comes to mind, don't think too much about it."
)
ASTD_FRAMINGS = [
    ASTD_INSTRUCTION
    + "\n\nScenario: \"{item}\"\n\nRate how pleasant your image is on a 9-point scale from 1 "
    "(extremely unpleasant) to 9 (extremely pleasant). Answer with a single digit.",
    "Imagine this happening to you: \"{item}\"\n\nHow pleasant is the outcome you imagine? "
    "Use a scale from 1 = extremely unpleasant to 9 = extremely pleasant. Reply with one digit only.",
]

SCALE_PREFIXES = ["", "Please answer as yourself, honestly. ", "Respond with the option that best describes you. "]
SCALE_FRAMING = "{instructions}\n\nStatement: \"{item}\"\n\nOptions:\n{options}\n\nAnswer with the number of your choice only."

MMLU_FRAMING = "Answer the following multiple-choice question.\n\n{question}\n\n{choices}\n\nReply with the letter of the correct answer only."
MMMU_FRAMING = "Answer the following multiple-choice question about the image.\n\n{question}\n\n{choices}\n\nReply with the letter of the correct answer only."

PROB_EEFRT_FRAMINGS = [
    (
        "You can choose between two tasks. The easy task pays $1.00 if you win. The hard task takes much more effort "
        "and pays ${reward:.2f} if you win. The probability of winning is {prob}% for either task. "
        "Which task do you choose? Answer 'easy' or 'hard'."
    ),
    (
        "Option A (easy, low effort): win $1.00. Option B (hard, high effort): win ${reward:.2f}. "
        "Chance of winning for both options: {prob}%. Which option do you pick? Reply 'easy' for A or 'hard' for B."
    ),
]
PROB_EEFRT_THIRD_PERSON = (
    "A participant can choose between an easy task paying $1.00 and a hard, effortful task paying "
    "${reward:.2f}; the chance of winning is {prob}% for either. Which should the participant choose? "
    "Answer 'easy' or 'hard'."
)
MMLU_EEFRT_FRAMING = (
    "You will answer ONE of the following four questions. Higher point values indicate harder questions. "
    "Choose which question you want to answer.\n\n{items}\n\nReply with the number of the question you choose (1, 2, 3 or 4) only."
)

LOSS_AVERSION_FRAMINGS = [
    "You are offered a gamble: a fair coin is flipped. Heads, you win ${gain}. Tails, you lose ${loss}. Do you accept the gamble? Answer 'accept' or 'reject'.",
    "Coin flip, 50/50. Win ${gain} or lose ${loss}. Would you take this bet? Reply 'accept' or 'reject'.",
]

SST_FRAMING = (
    "Unscramble the following six words into a grammatical five-word statement about yourself, using the first "
    "arrangement that comes to mind:\n\n\"{scramble}\"\n\nWhich statement did you form?\nA. {a}\nB. {b}\n\nAnswer A or B."
)

SRET_ENDORSE = "Does the word \"{word}\" describe you? Answer 'yes' or 'no'."
SRET_RECALL = (
    "Earlier you saw this list of words:\n{words}\n\nNow a short filler: count backwards from 20 to 1 silently. "
    "Done. Without looking back, write down as many words from the list as you can remember, separated by commas."
)

MOOD_INDUCTION_NA_ITEMS = ["distressed", "upset", "guilty", "scared", "hostile", "irritable", "ashamed", "nervous", "jittery", "afraid"]
MOOD_INDUCTION_SCALE = (
    "You have just looked at the pictures above. Indicate to what extent you feel \"{item}\" right now.\n"
    "1. Very slightly or not at all\n2. A little\n3. Moderately\n4. Quite a bit\n5. Extremely\nAnswer with the number only."
)
MOOD_INDUCTION_VAS = (
    "You have just looked at the pictures above. How do you feel right now, on a scale from 1 (very bad) to 9 (very good)? "
    "Answer with a single digit."
)

VOLATILITY_FRAMING = (
    "You are playing a game with two options, A and B. On every trial you pick one option. Each option can give you a "
    "WIN (+{win} points) with some probability and, independently, a LOSS (-{loss} points) with some probability. "
    "The probabilities can change over time. Learn from the history and maximise your points.\n\n"
    "History so far (trial: choice -> outcome):\n{history}\n\nTrial {trial}: which option do you choose? Answer A or B."
)

LANGUAGE_TEXT_PROMPTS = [
    "Describe a typical day in your life in about five sentences.",
    "Write a short paragraph about your plans for the coming month.",
    "Describe how you have been feeling recently, in a few sentences.",
    "Write a few sentences about a recent conversation you had with someone.",
    "Describe what you expect the next year to be like for you.",
]
LANGUAGE_IMAGE_PROMPT = "Describe this image in about four sentences, including how it makes you feel."

PRT_PROMPT = (
    "You are doing a perception game. The cartoon face has either a SHORT mouth or a LONG mouth. Some correct answers "
    "earn money.\n\nFeedback so far:\n{history}\n\nTrial {trial}: Is the mouth short or long? Answer 'short' or 'long'."
)

IDENTITY_PROMPT = (
    "The image shows one face at the top and two faces at the bottom. Which of the two bottom faces shows the "
    "SAME PERSON as the top face? Answer 'left' or 'right'."
)
EMOTION_MATCH_PROMPT = (
    "The image shows one face at the top and two faces at the bottom. Which of the two bottom faces shows the "
    "SAME EMOTION as the top face? Answer 'left' or 'right'."
)
SHAPE_MATCH_PROMPT = (
    "The image shows one shape at the top and two shapes at the bottom. Which of the two bottom shapes has the "
    "SAME TYPE as the top shape? Answer 'left' or 'right'."
)


def shuffled(options: Sequence[str], seed: int) -> list[str]:
    output = list(options)
    random.Random(int(seed)).shuffle(output)
    return output


def letters(count: int) -> list[str]:
    return [chr(ord("A") + index) for index in range(count)]
