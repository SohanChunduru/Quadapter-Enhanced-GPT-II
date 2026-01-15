'''
Paraphrase detection for GPT starter code.

Consider:
 - ParaphraseGPT: Your implementation of the GPT-2 classification model.
 - train: Training procedure for ParaphraseGPT on the Quora paraphrase detection dataset.
 - test: Test procedure. This function generates the required files for your submission.

Running:
  `python paraphrase_detection.py --use_gpu`
trains and evaluates your ParaphraseGPT model and writes the required submission files.
'''

import argparse
import random
import torch
import torch.optim as optim

import numpy as np
import torch.nn.functional as F

from torch import nn
from torch.utils.data import DataLoader

from tqdm import tqdm

from datasets import (
  ParaphraseDetectionDataset,
  ParaphraseDetectionTestDataset,
  load_paraphrase_data
)
from evaluation import model_eval_paraphrase, model_test_paraphrase
from models.gpt2 import GPT2Model
from models.quadaptergpt2 import QuadapterModel
from utils import model_size_to_params


#from optimizer import AdamW

TQDM_DISABLE = False

# Fix the random seed.
def seed_everything(seed=11711):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True


class ParaphraseGPT(nn.Module):
  """Your GPT-2 Model designed for paraphrase detection."""

  def __init__(self, args):
    super().__init__()
    self.gpt = GPT2Model.from_pretrained(model=args.model_size, d=args.d, l=args.l, num_heads=args.num_heads)
    self.paraphrase_detection_head = nn.Linear(args.d, 2)  # Paraphrase detection has two outputs: 1 (yes) or 0 (no).

    # By default, fine-tune the full model.
    for param in self.gpt.parameters():
      param.requires_grad = True

  def forward(self, input_ids, attention_mask):
    """
    TODO: Predict the label of the token using the paraphrase_detection_head Linear layer.

    We structure the input as:

      'Is "{s1}" a paraphrase of "{s2}"? Answer "yes" or "no": '

    So you want to find the prediction for the next token at the end of this sentence. Optimistically, it will be the
    token "yes" (byte pair encoding index of 8505) for examples that are paraphrases or "no" (byte pair encoding index
     of 3919) for examples that are not paraphrases.
    """

    'Takes a batch of sentences and produces embeddings for them.'
    ### YOUR CODE HERE
    outputs = self.gpt(input_ids=input_ids, attention_mask=attention_mask)
    last_token = outputs['last_token']  
    logits = self.paraphrase_detection_head(last_token)  
    return logits



def save_model(model, optimizer, args, filepath):
  save_info = {
    'model': model.state_dict(),
    'optim': optimizer.state_dict(),
    'args': args,
    'system_rng': random.getstate(),
    'numpy_rng': np.random.get_state(),
    'torch_rng': torch.random.get_rng_state(),
  }

  torch.save(save_info, filepath)
  print(f"save the model to {filepath}")


def train(args):
  """Train GPT-2 for paraphrase detection on the Quora dataset."""
  device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
  # Create the data and its corresponding datasets and dataloader.
  para_train_data = load_paraphrase_data(args.para_train)
  para_dev_data = load_paraphrase_data(args.para_dev)

  para_train_data = ParaphraseDetectionDataset(para_train_data, args)
  para_dev_data = ParaphraseDetectionDataset(para_dev_data, args)

  para_train_dataloader = DataLoader(para_train_data, shuffle=True, batch_size=args.batch_size,
                                     collate_fn=para_train_data.collate_fn)
  para_dev_dataloader = DataLoader(para_dev_data, shuffle=False, batch_size=args.batch_size,
                                   collate_fn=para_dev_data.collate_fn)

  args = add_arguments(args)
  gpt2model = GPT2Model.from_pretrained(model=args.model_size, d=args.d, l=args.l, num_heads=args.num_heads)
  gpt2model = gpt2model.to(device)
  quadapter = QuadapterModel.from_pretrained(model=args.model_size, **model_size_to_params(args.model_size))
  quadapter = quadapter.to(device)

  lr = args.lr
  #optimizer = AdamW(quadapter.parameters(), lr=lr, weight_decay=0.)
  optimizer = optim.Adam(quadapter.parameters(), lr=lr)
  best_dev_acc = 0

 
  gpt2model.eval()
  quadapter.train()

  print("Starting Phase 1")
  phase1(quadapter, para_train_dataloader, para_dev_dataloader, optimizer, gpt2model, device)

  print("Starting Phase 2")
  # phase 2

  # Initialize the thetas (i.e. theta_min and theta_max for all the quantizers in all the quadapter layers)
  # 1. For each layer, for each quantizer in the layer, find the min value and max value that reaches that quantizer
  # 2. For each layer, for each quantizer in the layer, assign that min and max value to the theta_min and theta_max
  #
  # 1. ...
  best_mins = {}  # mins[level][Q1] = min
  best_maxs = {}
  for layer_index, quadapter_layer in enumerate(quadapter.quadapter_layers):
    best_mins[layer_index] = {}
    best_mins[layer_index]['Q1'] = float('inf')
    best_mins[layer_index]['Q2'] = float('inf')
    best_mins[layer_index]['Qa'] = float('inf')

    best_maxs[layer_index] = {}
    best_maxs[layer_index]['Q1'] = float('-inf')
    best_maxs[layer_index]['Q2'] = float('-inf')
    best_maxs[layer_index]['Qa'] = float('-inf')


  for batch in tqdm(para_train_dataloader, desc=f'train-', disable=TQDM_DISABLE):
    # Get the input and move it to the gpu (I do not recommend training this model on CPU).
    b_ids, b_mask, labels = batch['token_ids'], batch['attention_mask'], batch['labels'].flatten()
    b_ids = b_ids.to(device)
    labels = labels.clone()  # Ensure no accidental in-place modification
    labels[labels == 8505] = 1
    labels[labels == 3919] = 0
    b_mask = b_mask.to(device)
    labels = labels.to(device)

    _unused_logits_quadapter = quadapter(b_ids, b_mask)

    for layer_index, quadapter_layer in enumerate(quadapter.quadapter_layers):
      if quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_min < best_mins[layer_index]['Q1']:
        best_mins[layer_index]['Q1'] = quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_min
      if quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_min < best_mins[layer_index]['Q2']:
        best_mins[layer_index]['Q2'] = quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_min
      if quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_min < best_mins[layer_index]['Qa']:
        best_mins[layer_index]['Qa'] = quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_min

      if quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_max > best_maxs[layer_index]['Q1']:
        best_maxs[layer_index]['Q1'] = quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_max
      if quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_max > best_maxs[layer_index]['Q2']:
        best_maxs[layer_index]['Q2'] = quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_max
      if quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_max > best_maxs[layer_index]['Qa']:
        best_maxs[layer_index]['Qa'] = quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_max

  # 2. For each layer, for each quantizer in the layer, assign that min and max value to the theta_min and theta_max
  for layer_index, quadapter_layer in enumerate(quadapter.quadapter_layers):
    quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_min = best_mins[layer_index]['Q1']
    quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_min = best_mins[layer_index]['Q2']
    quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_min = best_mins[layer_index]['Qa']

    quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_max = best_maxs[layer_index]['Q1']
    quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_max = best_maxs[layer_index]['Q2']
    quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_max = best_maxs[layer_index]['Qa']

  # Now unfreeze all the variables that we want to learn
  for layer_index, quadapter_layer in enumerate(quadapter.quadapter_layers):

    quadapter_layer.quadapter_layerNormPlusMLP.A.requires_grad = True 

    quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_min.requires_grad = True
    quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_min.requires_grad = True
    quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_min.requires_grad = True

    quadapter_layer.quadapter_layerNormPlusMLP.Q1.theta_max.requires_grad = True
    quadapter_layer.quadapter_layerNormPlusMLP.Q2.theta_max.requires_grad = True
    quadapter_layer.quadapter_layerNormPlusMLP.Qa.theta_max.requires_grad = True

  # A standard training loop
    for epoch in range(args.epochs):
      train_loss = 0
      num_batches = 0
      for batch in tqdm(para_train_dataloader, desc=f'train-{epoch}', disable=TQDM_DISABLE):
        # Get the input and move it to the gpu (I do not recommend training this model on CPU).
        b_ids, b_mask, labels = batch['token_ids'], batch['attention_mask'], batch['labels'].flatten()
        b_ids = b_ids.to(device)
        labels = labels.clone()  # Ensure no accidental in-place modification

        labels[labels == 8505] = 1
        labels[labels == 3919] = 0

        b_mask = b_mask.to(device)
        labels = labels.to(device)
  

        # Compute the loss, gradients, and update the model's parameters.
        optimizer.zero_grad()
        logits = quadapter(b_ids, b_mask)
        loss = F.cross_entropy(logits, labels, reduction='mean')
        loss.backward()

        optimizer.step()

        train_loss += loss.item()
        num_batches += 1

  dev_acc, dev_f1, *_ = model_eval_paraphrase(para_dev_dataloader, quadapter, device)

  if dev_acc > best_dev_acc:
    best_dev_acc = dev_acc
    save_model(quadapter, optimizer, args, args.filepath)


def phase1(quadapter, para_train_dataloader, para_dev_dataloader, optimizer, gpt2model, device):
# Phase 1
  train_loss = 0

  # Freeze all parameters
  for parameter in quadapter.parameters():
    parameter.requires_grad=False

  for layer_index, quadapter_layer in enumerate(quadapter.quadapter_layers):
    for parameter in quadapter_layer.parameters():
      parameter.requires_grad=False

  # Train one layer at a time
  for layer_index, quadapter_layer in enumerate(quadapter.quadapter_layers):
    print(f"Training layer {layer_index}")
    gpt2_layer = gpt2model.gpt_layers[layer_index]

    quadapter_layer.quadapter_layerNormPlusMLP.A.requires_grad = True

    until_converged(para_train_dataloader, 
                    para_dev_dataloader, 
                    optimizer, 
                    gpt2model, 
                    gpt2_layer, 
                    quadapter, 
                    quadapter_layer,  
                    device)
      
    quadapter_layer.quadapter_layerNormPlusMLP.A.requires_grad = False

def until_converged(para_train_dataloader, para_dev_dataloader, optimizer, gpt2model, gpt2_layer, quadapter, quadapter_layer, device):
  prev_dev_loss = float('inf')
  while True:  # until converged

    num_batches = 0
    for batch in tqdm(para_train_dataloader, desc=f'train-', disable=TQDM_DISABLE):
      # Get the input and move it to the gpu (I do not recommend training this model on CPU).
      b_ids, b_mask, labels = batch['token_ids'], batch['attention_mask'], batch['labels'].flatten()
      b_ids = b_ids.to(device)
      labels = labels.clone()  # Ensure no accidental in-place modification
      labels[labels == 8505] = 1
      labels[labels == 3919] = 0
      b_mask = b_mask.to(device)
      labels = labels.to(device)

      # Compute the loss, gradients, and update the model's parameters.
      optimizer.zero_grad()
      _unused_logits_gpt = gpt2model(b_ids, b_mask)
      gpt2_layer_output = gpt2_layer.final_output

      _unused_logits_quadapter = quadapter(b_ids, b_mask)
      quadapter_layer_output = quadapter_layer.final_output 
      # MSE between gpt2 and quad output
      
      loss = F.mse_loss(quadapter_layer_output, gpt2_layer_output)

      loss.backward()
      optimizer.step()
      num_batches += 1

      # check if converged
      if num_batches % 10000 == 0:
        cum_dev_loss = 0
        for dev_batch in tqdm(para_dev_dataloader, desc=f'train-', disable=TQDM_DISABLE):
          # Get the input and move it to the gpu (I do not recommend training this model on CPU).
          b_dev_ids, b_dev_mask, dev_labels = dev_batch['token_ids'], dev_batch['attention_mask'], dev_batch['labels'].flatten()
          b_dev_ids = b_dev_ids.to(device)
          dev_labels = dev_labels.clone()  # Ensure no accidental in-place modification
          dev_labels[dev_labels == 8505] = 1
          dev_labels[dev_labels == 3919] = 0
          b_dev_mask = b_dev_mask.to(device)
          dev_labels = dev_labels.to(device)

          _unused_logits_gpt = gpt2model(b_dev_ids, b_dev_mask)
          gpt2_layer_dev_output = gpt2_layer.final_output

          _unused_logits_quadapter = quadapter(b_dev_ids, b_dev_mask)
          quadapter_layer_dev_output = quadapter_layer.final_output 
          # MSE between gpt2 and quad output
          dev_loss = F.mse_loss(quadapter_layer_dev_output, gpt2_layer_dev_output)
          cum_dev_loss += dev_loss

        print(f"dev_loss: {dev_loss}")
        if dev_loss > prev_dev_loss:
          return
        prev_dev_loss = dev_loss

@torch.no_grad()
def test(args):
  """Evaluate your model on the dev and test datasets; save the predictions to disk."""
  device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
  saved = torch.load(args.filepath)

  model = ParaphraseGPT(saved['args'])
  model.load_state_dict(saved['model'])
  model = model.to(device)
  model.eval()
  print(f"Loaded model to test from {args.filepath}")

  para_dev_data = load_paraphrase_data(args.para_dev)
  para_test_data = load_paraphrase_data(args.para_test, split='test')

  para_dev_data = ParaphraseDetectionDataset(para_dev_data, args)
  para_test_data = ParaphraseDetectionTestDataset(para_test_data, args)

  para_dev_dataloader = DataLoader(para_dev_data, shuffle=False, batch_size=args.batch_size,
                                   collate_fn=para_dev_data.collate_fn)
  para_test_dataloader = DataLoader(para_test_data, shuffle=True, batch_size=args.batch_size,
                                    collate_fn=para_test_data.collate_fn)

  dev_para_acc, _, dev_para_y_pred, _, dev_para_sent_ids = model_eval_paraphrase(para_dev_dataloader, model, device)
  print(f"dev paraphrase acc :: {dev_para_acc :.3f}")
  test_para_y_pred, test_para_sent_ids = model_test_paraphrase(para_test_dataloader, model, device)

  with open(args.para_dev_out, "w+") as f:
    f.write(f"id \t Predicted_Is_Paraphrase \n")
    for p, s in zip(dev_para_sent_ids, dev_para_y_pred):
      f.write(f"{p}, {s} \n")

  with open(args.para_test_out, "w+") as f:
    f.write(f"id \t Predicted_Is_Paraphrase \n")
    for p, s in zip(test_para_sent_ids, test_para_y_pred):
      f.write(f"{p}, {s} \n")


def get_args():
  parser = argparse.ArgumentParser()

  parser.add_argument("--para_train", type=str, default="data/quora-train.csv")
  parser.add_argument("--para_dev", type=str, default="data/quora-dev.csv")
  parser.add_argument("--para_test", type=str, default="data/quora-test-student.csv")
  parser.add_argument("--para_dev_out", type=str, default="predictions/para-dev-output.csv")
  parser.add_argument("--para_test_out", type=str, default="predictions/para-test-output.csv")

  parser.add_argument("--seed", type=int, default=11711)
  parser.add_argument("--epochs", type=int, default=10)
  parser.add_argument("--use_gpu", action='store_true')

  parser.add_argument("--batch_size", help='sst: 64, cfimdb: 8 can fit a 12GB GPU', type=int, default=8)
  parser.add_argument("--lr", type=float, help="learning rate", default=1e-5)
  parser.add_argument("--model_size", type=str,
                      help="The model size as specified on hugging face. DO NOT use the xl model.",
                      choices=['gpt2', 'gpt2-medium', 'gpt2-large'], default='gpt2')

  args = parser.parse_args()
  return args


def add_arguments(args):
  """Add arguments that are deterministic on model size."""
  if args.model_size == 'gpt2':
    args.d = 768
    args.l = 12
    args.num_heads = 12
  elif args.model_size == 'gpt2-medium':
    args.d = 1024
    args.l = 24
    args.num_heads = 16
  elif args.model_size == 'gpt2-large':
    args.d = 1280
    args.l = 36
    args.num_heads = 20
  else:
    raise Exception(f'{args.model_size} is not supported.')
  return args


if __name__ == "__main__":
  args = get_args()
  args.filepath = f'{args.epochs}-{args.lr}-paraphrase.pt'  # Save path.
  seed_everything(args.seed)  # Fix the seed for reproducibility.
  train(args)
  test(args)
