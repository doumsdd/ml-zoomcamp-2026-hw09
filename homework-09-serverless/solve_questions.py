#!/usr/bin/env python3
"""Solve Homework 9 Questions 1-4"""

import sys
import numpy as np
from PIL import Image
from io import BytesIO
from urllib.request import urlopen
import onnxruntime as ort

# Paths
MODEL_DIR = r"C:\Users\mamad\.cline\data\workspaces\chat\homework-09-serverless"
MODEL_PATH = f"{MODEL_DIR}/hair_classifier_v1.onnx"
SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"


def download_image(url):
    with urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]


def question1():
    """Load the model and look at input/output nodes."""
    print("=" * 60)
    print("QUESTION 1 — Look at the ONNX graph")
    print("=" * 60)
    
    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"],
    )
    
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    
    for inp in inputs:
        print(f"  Input: {inp.name}, shape: {inp.shape}")
    for out in outputs:
        print(f"  Output: {out.name}, shape: {out.shape}")
    
    output_node_name = outputs[0].name
    print(f"\n>>> Reponse Q1: Le nœud de sortie est '{output_node_name}'")
    return output_node_name


def question2():
    """What target size does prepare_image use?"""
    print("\n" + "=" * 60)
    print("QUESTION 2 — Target size")
    print("=" * 60)
    
    # The code explicitly uses (200, 200)
    target_size = (200, 200)
    print(f"\n>>> Réponse Q2: {target_size[0]}x{target_size[1]} (200x200)")
    return target_size


def question3():
    """Normalized input value for R channel."""
    print("\n" + "=" * 60)
    print("QUESTION 3 — Normalized input")
    print("=" * 60)
    
    image = download_image(SAMPLE_URL)
    prepared = prepare_image(image)
    
    first_r_value = prepared[0, 0, 0, 0]
    rounded_value = round(first_r_value, 3)
    
    print(f"  Image taille originale: {image.size}")
    print(f"  Shape après preprocessing: {prepared.shape}")
    print(f"  Première valeur canal R (tensor[0,0,0,0]): {first_r_value}")
    print(f"\n>>> Réponse Q3: {rounded_value}")
    return rounded_value


def question4():
    """Local ONNX inference."""
    print("\n" + "=" * 60)
    print("QUESTION 4 — Local ONNX inference")
    print("=" * 60)
    
    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"],
    )
    
    image = download_image(SAMPLE_URL)
    prepared = prepare_image(image)
    
    output = session.run(
        ["output"],
        {"input": prepared},
    )[0]
    
    probability = float(output[0, 0])
    rounded_prob = round(probability, 3)
    
    print(f"  Probabilité straight: {probability}")
    print(f"\n>>> Réponse Q4: {rounded_prob}")
    return rounded_prob


if __name__ == "__main__":
    q1 = question1()
    q2 = question2()
    q3 = question3()
    q4 = question4()
    
    print("\n" + "=" * 60)
    print("RÉSUMÉ DES RÉPONSES")
    print("=" * 60)
    print(f"Q1 (output node name):  {q1}")
    print(f"Q2 (target size):       {q2}")
    print(f"Q3 (normalized R val):  {q3}")
    print(f"Q4 (inference prob):    {q4}")
