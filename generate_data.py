"""Build the 500-example teaching corpus and the 400/50/50 split.

Examples stay inside a small everyday vocabulary with recurring patterns.
Validation and test keep new combinations of patterns that training already uses.
"""

from __future__ import annotations

import random
from pathlib import Path

from tokenizer import split_text

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 42
MAX_CONTENT_TOKENS = 15  # + <bos> + <eos> = 17


def add(bucket: list[str], text: str) -> None:
    text = " ".join(text.split())
    if not text.endswith((".", "?")):
        raise ValueError(f"example must end with . or ?: {text}")
    n = len(split_text(text))
    if n > MAX_CONTENT_TOKENS:
        raise ValueError(f"{n} content tokens (max {MAX_CONTENT_TOKENS}): {text}")
    bucket.append(text)


def unique(examples: list[str]) -> list[str]:
    seen = set()
    out = []
    for ex in examples:
        key = " ".join(split_text(ex))
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    return out


def build_pools() -> tuple[list[str], list[str], list[str]]:
    train: list[str] = []
    val: list[str] = []
    test: list[str] = []

    animals = ["cat", "dog", "bird", "fish", "mouse", "horse", "cow", "duck"]
    drinks = {
        "cat": "milk",
        "dog": "water",
        "bird": "water",
        "fish": "water",
        "mouse": "milk",
        "horse": "water",
        "cow": "water",
        "duck": "water",
    }
    foods = {
        "cat": "fish",
        "dog": "meat",
        "bird": "rice",
        "fish": "bread",
        "mouse": "bread",
        "horse": "apples",
        "cow": "rice",
        "duck": "bread",
    }
    places = ["table", "shelf", "floor", "bed", "chair", "box", "park", "house", "garden", "kitchen"]
    objects = ["book", "cup", "ball", "bag", "toy", "pen", "letter"]
    weather = ["sunny", "cold", "hot", "rainy", "windy", "cloudy", "warm"]
    people_like = [("i", "like"), ("you", "like"), ("we", "like"), ("they", "like"),
                   ("he", "likes"), ("she", "likes")]
    like_foods = ["apples", "bananas", "bread", "rice", "cake", "soup", "tea", "milk", "meat", "fish"]

    # Animal drinking / eating: recurring subject-verb-object frames.
    for animal in animals:
        add(train, f"the {animal} drinks {drinks[animal]} .")
        add(train, f"the {animal} eats {foods[animal]} .")
        add(train, f"a {animal} drinks {drinks[animal]} .")
        add(train, f"the {animal} wants {foods[animal]} .")
        add(train, f"the {animal} sees the {objects[animals.index(animal) % len(objects)]} .")

    extra_drink = [
        ("cat", "water"), ("dog", "milk"), ("bird", "milk"), ("mouse", "water"),
        ("horse", "milk"), ("cow", "milk"), ("duck", "milk"), ("fish", "milk"),
    ]
    for animal, drink in extra_drink:
        add(train, f"the {animal} drinks {drink} .")

    extra_eat = [
        ("cat", "meat"), ("dog", "bread"), ("bird", "bread"), ("mouse", "rice"),
        ("horse", "bread"), ("cow", "bread"), ("duck", "rice"), ("fish", "rice"),
        ("cat", "bread"), ("dog", "rice"),
    ]
    for animal, food in extra_eat:
        add(train, f"the {animal} eats {food} .")

    # Held-out animal + drink/eat combinations. Words still appear in training.
    add(val, "the cat drinks tea .")
    add(val, "the dog eats cake .")
    add(val, "the bird wants soup .")
    add(val, "a horse eats apples .")
    add(val, "the duck drinks tea .")
    add(test, "the mouse drinks tea .")
    add(test, "the cow eats cake .")
    add(test, "the fish wants soup .")
    add(test, "a duck eats rice .")
    add(test, "the horse drinks tea .")

    # Food preferences.
    for person, verb in people_like:
        for food in like_foods:
            add(train, f"{person} {verb} {food} .")
    add(train, "my cat likes milk .")
    add(train, "my dog likes meat .")
    add(train, "her bird likes rice .")
    add(train, "his horse likes apples .")
    add(train, "his cat likes fish .")
    add(val, "i like soup .")
    add(val, "she likes tea .")
    add(val, "we like cake .")
    add(val, "my mouse likes bread .")
    add(test, "you like soup .")
    add(test, "he likes tea .")
    add(test, "they like cake .")
    add(test, "her duck likes bread .")

    # Places.
    for i, obj in enumerate(objects):
        for j, place in enumerate(places):
            if (i + j) % 2 == 0:
                add(train, f"the {obj} is on the {place} .")
            else:
                add(train, f"the {obj} is in the {place} .")
    add(train, "the cup is on the table .")
    add(train, "the book is on the shelf .")
    add(train, "the ball is in the box .")
    add(train, "the bag is on the chair .")
    add(train, "the pen is on the table .")
    add(val, "the toy is on the shelf .")
    add(val, "the letter is in the bag .")
    add(val, "the cup is in the garden .")
    add(val, "the book is on the bed .")
    add(test, "the pen is on the shelf .")
    add(test, "the ball is in the bag .")
    add(test, "the toy is in the kitchen .")
    add(test, "the letter is on the chair .")

    # Weather.
    for w in weather:
        add(train, f"today is {w} .")
        add(train, f"today is {w} and warm ." if w != "warm" else "today is warm and sunny .")
    add(train, "today is cold and windy .")
    add(train, "today is hot and sunny .")
    add(train, "today is rainy and cold .")
    add(train, "today is cloudy and windy .")
    add(val, "today is windy and cold .")
    add(val, "today is sunny and hot .")
    add(test, "today is cloudy and cold .")
    add(test, "today is rainy and windy .")

    # Activities.
    readers = ["he", "she", "i", "you", "we", "they"]
    for person in readers:
        verb_read = "reads" if person in {"he", "she"} else "read"
        verb_write = "writes" if person in {"he", "she"} else "write"
        add(train, f"{person} {verb_read} a book .")
        add(train, f"{person} {verb_write} a letter .")
        play = "plays" if person in {"he", "she"} else "play"
        add(train, f"{person} {play} with a ball .")
        look = "looks" if person in {"he", "she"} else "look"
        add(train, f"{person} {look} at the bird .")
    add(train, "he reads a letter .")
    add(train, "she writes a book .")
    add(train, "the boy reads a book .")
    add(train, "the girl writes a letter .")
    add(train, "mom reads a book .")
    add(train, "dad plays with a ball .")
    add(val, "he reads a book in the house .")
    add(val, "the girl plays with a ball .")
    add(val, "we look at the duck .")
    add(test, "she writes a letter in the house .")
    add(test, "the boy plays with a ball .")
    add(test, "they look at the horse .")

    # Two-sentence context: state then need.
    hungry_food = {
        "cat": "fish", "dog": "meat", "bird": "rice", "mouse": "bread",
        "horse": "apples", "cow": "rice", "duck": "bread", "fish": "bread",
    }
    thirsty_drink = {
        "cat": "milk", "dog": "water", "bird": "water", "mouse": "milk",
        "horse": "water", "cow": "water", "duck": "water", "fish": "water",
    }
    for animal in animals:
        add(train, f"the {animal} is hungry . it wants {hungry_food[animal]} .")
        add(train, f"the {animal} is thirsty . it wants {thirsty_drink[animal]} .")
        add(train, f"the {animal} is happy . it plays in the garden .")
        add(train, f"the {animal} is sad . it sits on the bed .")
    add(train, "the cat is hungry . it wants fish .")
    add(train, "the dog is thirsty . it wants water .")
    add(val, "the cat is hungry . it wants meat .")
    add(val, "the dog is thirsty . it wants milk .")
    add(val, "the bird is happy . it plays in the park .")
    add(test, "the mouse is hungry . it wants rice .")
    add(test, "the horse is thirsty . it wants milk .")
    add(test, "the cow is happy . it plays in the park .")

    # Animals in places, motion, simple states.
    for i, animal in enumerate(animals):
        place = places[i % len(places)]
        add(train, f"the {animal} is on the {place} .")
        add(train, f"the {animal} sits on the {place} .")
        add(train, f"the {animal} sleeps on the bed .")
        add(train, f"the {animal} runs in the park .")
        add(train, f"the {animal} walks in the garden .")
        add(train, f"the {animal} plays in the house .")
        add(train, f"the small {animal} is happy .")
        add(train, f"the big {animal} is sad .")
    add(val, "the cat sits on the shelf .")
    add(val, "the dog runs in the garden .")
    add(val, "the small bird is sad .")
    add(test, "the mouse sits on the shelf .")
    add(test, "the horse walks in the park .")
    add(test, "the big duck is happy .")

    # Questions and short answers.
    for animal in animals:
        add(train, f"is the {animal} hungry ?")
        add(train, f"is the {animal} thirsty ?")
    add(train, "is the cat happy ?")
    add(train, "is the dog sad ?")
    add(train, "is today sunny ?")
    add(train, "is today cold ?")
    add(val, "is the bird happy ?")
    add(val, "is today rainy ?")
    add(test, "is the mouse sad ?")
    add(test, "is today windy ?")

    # School / home / colors, still inside the same small language.
    add(train, "the boy is at school .")
    add(train, "the girl is at school .")
    add(train, "mom is in the kitchen .")
    add(train, "dad is in the garden .")
    add(train, "the red ball is on the floor .")
    add(train, "the blue cup is on the table .")
    add(train, "the green bag is on the chair .")
    add(train, "the yellow toy is in the box .")
    add(train, "i find a red pen .")
    add(train, "i find a blue cup .")
    add(train, "she finds a blue book .")
    add(train, "he jumps on the bed .")
    add(train, "she jumps on the bed .")
    add(train, "the dog jumps in the park .")
    add(train, "we walk to the house .")
    add(train, "they walk to school .")
    add(train, "the bird is in the tree .")
    add(train, "a bird sits in the tree .")
    add(train, "the cat looks at the bird .")
    add(train, "the cat sat on the mat .")
    add(train, "the dog sat on the mat .")
    add(train, "the cat sat on the bed .")
    add(train, "a cat sat on the chair .")
    add(train, "the dog sat on the floor .")
    add(train, "the bird sat on the shelf .")
    add(val, "the mouse sat on the mat .")
    add(test, "the horse sat on the mat .")
    add(train, "the dog looks at the cat .")
    add(train, "this book is big .")
    add(train, "that cup is small .")
    add(train, "this is my bag .")
    add(train, "that is her pen .")
    add(train, "i am happy today .")
    add(train, "i am sad today .")
    add(train, "she is sad today .")
    add(train, "he is at home now .")
    add(train, "we are in the park now .")
    add(train, "the cow is in the garden .")
    add(train, "the horse is in the park .")
    add(train, "can the cat see the bird ?")
    add(train, "can the dog find the ball ?")
    add(train, "the mouse has a small bed .")
    add(train, "the duck has a big box .")
    add(val, "the girl is at home .")
    add(val, "the red cup is on the shelf .")
    add(val, "he finds a green pen .")
    add(val, "can the bird see the cat ?")
    add(test, "the boy is at home .")
    add(test, "the blue ball is on the floor .")
    add(test, "she finds a yellow pen .")
    add(test, "can the mouse see the duck ?")

    # Full-length examples: 15 content tokens so shifted input uses all 16 positions.
    long_train = [
        "the small red cat sat on the big blue chair and the dog sleeps .",
        "the small blue dog sits on the big red bed and the cat sleeps .",
        "the happy girl reads a book and the sad boy writes a letter .",
        "the hungry cat wants fish and the thirsty dog wants water .",
        "mom is in the kitchen and dad is in the garden with the dog .",
        "the book is on the table and the cup is on the shelf today .",
        "i like apples and she likes bananas and he likes cake today .",
        "the bird sits in the tree and the cat looks at the bird .",
        "today is sunny and warm and the children play in the park .",
        "the small mouse eats bread and the big horse drinks water .",
        "we walk to the house and they walk to school with a bag .",
        "the green ball is on the floor and yellow toy is in the box .",
        "she finds a blue pen and he finds a red book on the table .",
        "the cow is in the garden and the duck is in the park today .",
        "this cup is small and that bag is big and the box is red .",
        "the thirsty horse wants water and the hungry cow wants rice .",
    ]
    for text in long_train:
        add(train, text)
    add(val, "the small red dog sits on the big blue chair and the cat sleeps .")
    add(val, "the hungry dog wants meat and the thirsty cat wants milk .")
    add(test, "the small blue cat sits on the big red bed and the dog sleeps .")
    add(test, "the hungry bird wants rice and the thirsty mouse wants milk .")

    # Extra short variety so the set is not one template copied hundreds of times.
    extras_train = [
        "the cat likes milk .",
        "the dog likes water .",
        "please sit on the chair .",
        "please put the cup on the table .",
        "the children play with a ball .",
        "the children read a book .",
        "it is cold today .",
        "it is hot today .",
        "it is rainy now .",
        "the sun is hot today .",
        "the sun is warm today .",
        "i see a small bird .",
        "you see a big dog .",
        "she has a red bag .",
        "he has a blue ball .",
        "we have a yellow cup .",
        "they have a green book .",
        "the fish is in the water .",
        "the duck is in the water .",
        "a mouse runs on the floor .",
        "a horse walks in the garden .",
        "the girl likes the small cat .",
        "the boy likes the big dog .",
        "mom likes hot tea .",
        "dad likes cold milk .",
        "the soup is hot .",
        "the tea is warm .",
        "the milk is cold .",
        "the cake is on the table .",
        "the bread is in the box .",
        "the rice is in the bag .",
        "the apples are on the shelf .",
        "the bananas are in the bag .",
        "i eat bread and rice .",
        "you eat cake and soup .",
        "we eat bread and cake .",
        "she eats cake and soup .",
        "he drinks tea and milk .",
        "they drink water and tea .",
        "the cat and the dog play .",
        "the bird and the duck sit .",
        "the boy and the girl read .",
        "mom and dad walk home .",
        "come to the kitchen now .",
        "come to the garden now .",
        "the toy is for the girl .",
        "the ball is for the boy .",
        "this letter is for mom .",
        "that book is for dad .",
        "the park is big .",
        "the house is small .",
        "the school is near the park .",
        "the garden is near the house .",
        "i sit on the chair and read .",
        "she sits on the bed and writes .",
        "he stands in the kitchen now .",
        "she stands in the garden now .",
        "they stand in the garden now .",
        "we stand in the park now .",
        "the cat can jump on the bed .",
        "the dog can jump on the bed .",
        "the dog can run in the park .",
        "the cat can run in the garden .",
        "the horse can run in the garden .",
        "the bird can sit in the tree .",
        "the horse can walk in the garden .",
        "is the soup hot ?",
        "is the milk cold ?",
        "is the bag red ?",
        "is the pen blue ?",
        "where is the cat ?",
        "where is the book ?",
        "where is my cup ?",
        "where is her bag ?",
        "the cat is here .",
        "the dog is here .",
        "the book is there .",
        "my cup is here .",
        "her bag is there .",
        "good morning mom .",
        "good morning dad .",
        "good morning cat .",
        "the girl says hello .",
        "the boy says hello .",
        "i want a red apple .",
        "she wants a yellow banana .",
        "he wants a red apple .",
        "i want a yellow banana .",
        "he wants a big cake .",
        "we want hot soup .",
        "they want cold milk .",
        "the window is in the house .",
        "the window is in the kitchen .",
        "the door is in the house .",
        "open the door now .",
        "open the door please .",
        "please put the bag on the chair .",
        "open the box now .",
        "the lamp is on the table .",
        "the lamp is on the shelf .",
        "the lamp is on the floor .",
        "turn to the next page .",
        "turn to the next page now .",
        "read the next page now .",
        "the page is in the book .",
        "this page is for you .",
        "the river is near the park .",
        "the cow drinks from the river .",
        "the horse drinks from the river .",
        "the horse walks to the river .",
        "we sit near the river .",
        "the morning is cold .",
        "the morning is sunny .",
        "in the morning i drink tea .",
        "in the morning you drink milk .",
        "in the morning she drinks milk .",
        "at night the cat sleeps .",
        "at night the dog sleeps .",
        "the night is cold and windy .",
        "the night is warm and cloudy .",
    ]
    for text in extras_train:
        add(train, text)

    extras_val = [
        "the children play in the garden .",
        "please put the book on the shelf .",
        "the soup is cold .",
        "where is the dog ?",
        "i want a blue cup .",
        "the night is rainy and cold .",
        "the cow walks to the river .",
        "open the bag now .",
        "the lamp is on the chair .",
        "good morning girl .",
        "the horse can run in the park .",
        "they drink milk and tea .",
        "the bananas are on the table .",
        "at night the bird sleeps .",
        "this page is for mom .",
        "the door is in the kitchen .",
        "she wants a red apple .",
        "is the tea hot ?",
        "the cat is there .",
        "we sit near the house .",
    ]
    extras_test = [
        "the children read in the house .",
        "please put the cup on the shelf .",
        "the tea is cold .",
        "where is the bird ?",
        "he wants a green bag .",
        "the night is cloudy and cold .",
        "the duck walks to the river .",
        "open the door now please .",
        "the lamp is on the bed .",
        "good morning boy .",
        "the mouse can run on the floor .",
        "we drink water and milk .",
        "the apples are on the table .",
        "at night the mouse sleeps .",
        "this page is for dad .",
        "the door is in the garden .",
        "he wants a yellow banana .",
        "is the cake warm ?",
        "the dog is here .",
        "they sit near the river .",
    ]
    for text in extras_val:
        add(val, text)
    for text in extras_test:
        add(test, text)

    train = unique(train)
    val = unique(val)
    test = unique(test)
    return train, val, test


def fill_to_quota(train: list[str], val: list[str], test: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Keep 400/50/50 unique examples. Extra generated train lines are trimmed."""
    used = set(" ".join(split_text(x)) for x in val + test)
    train = [x for x in unique(train) if " ".join(split_text(x)) not in used]
    val = unique(val)
    test = unique(test)

    if len(val) < 50 or len(test) < 50:
        raise RuntimeError(f"not enough val/test examples: val={len(val)} test={len(test)}")
    if len(train) < 400:
        raise RuntimeError(f"not enough train examples: {len(train)}")
    val = val[:50]
    test = test[:50]

    needed = set()
    for ex in val + test:
        needed.update(split_text(ex))

    rng = random.Random(SEED)
    long_train = [x for x in train if len(split_text(x)) == MAX_CONTENT_TOKENS]
    short_train = [x for x in train if len(split_text(x)) != MAX_CONTENT_TOKENS]
    rng.shuffle(short_train)

    selected = list(long_train)
    covered = set()
    for ex in selected:
        covered.update(split_text(ex))

    # Keep at least one training example for every token used in val/test.
    for tok in sorted(needed):
        if tok in covered:
            continue
        for ex in short_train:
            if tok in split_text(ex) and ex not in selected:
                selected.append(ex)
                covered.update(split_text(ex))
                break
        else:
            raise RuntimeError(f"validation/test token {tok!r} never appears in training")

    for ex in short_train:
        if len(selected) >= 400:
            break
        if ex not in selected:
            selected.append(ex)

    if len(selected) != 400:
        raise RuntimeError(f"could not fill 400 training examples, got {len(selected)}")

    train_tokens = set()
    for ex in selected:
        train_tokens.update(split_text(ex))
    missing = sorted(needed - train_tokens)
    if missing:
        raise RuntimeError(f"trimmed training split lost tokens: {missing}")

    rng.shuffle(selected)
    return selected, val, test


def write_split(path: Path, examples: list[str]) -> None:
    path.write_text("\n".join(examples) + "\n", encoding="utf-8")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    train, val, test = fill_to_quota(*build_pools())
    corpus = train + val + test
    if len(corpus) != 500:
        raise RuntimeError(f"corpus size is {len(corpus)}, expected 500")
    write_split(DATA / "train.txt", train)
    write_split(DATA / "val.txt", val)
    write_split(DATA / "test.txt", test)
    write_split(DATA / "corpus.txt", corpus)
    print(f"wrote {len(train)} train, {len(val)} val, {len(test)} test")
    print(f"full-length train examples: {sum(1 for x in train if len(split_text(x)) == MAX_CONTENT_TOKENS)}")


if __name__ == "__main__":
    main()
