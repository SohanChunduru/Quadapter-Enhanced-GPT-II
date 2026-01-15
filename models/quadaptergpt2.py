import torch
from torch import nn
from transformers import GPT2Model as OpenAIGPT2Model

from config import GPT2Config
from models.base_gpt import GPTPreTrainedModel
from models.gpt2 import GPT2Model
from modules.gpt2_layer import GPT2Layer
from modules.quadapter_layer import QuadapterLayer
from utils import get_extended_attention_mask


class QuadapterModel(nn.Module):
  """
  The GPT model returns the final embeddings for each token in a sentence.

  The model consists of:
  1. Embedding layers (used in self.embed).
  2. A stack of n GPT layers (used in self.encode).
  3. A linear transformation layer for the [CLS] token (used in self.forward, as given).
  """

  def __init__(self, config, gpt2_model):
    super().__init__()
    self.config = config
    self.dtype = gpt2_model.dtype

    # Embedding layers.
    self.word_embedding = gpt2_model.word_embedding
    self.pos_embedding = gpt2_model.pos_embedding
    self.embed_dropout = gpt2_model.embed_dropout

    # Register position_ids (1, len position emb) to buffer because it is a constant.
    position_ids = torch.arange(config.max_position_embeddings).unsqueeze(0)
    self.register_buffer('position_ids', position_ids)

    # GPT-2 layers.
    quadapter_layers_array = []
    for gpt2_layer in gpt2_model.gpt_layers:
      quadapter_layer = QuadapterLayer(config, gpt2_layer)
      quadapter_layers_array.append(quadapter_layer)
    self.quadapter_layers = nn.ModuleList(quadapter_layers_array)
    #self.quadapter_layers = nn.ModuleList([QuadapterLayer(config) for _ in range(config.num_hidden_layers)])

    # [CLS] token transformations.
    self.pooler_dense = gpt2_model.pooler_dense
    self.pooler_af = nn.Tanh()

    # Final layer norm.
    self.final_layer_norm = gpt2_model.final_layer_norm

  def embed(self, input_ids):
    input_shape = input_ids.size()
    seq_length = input_shape[1]

    input_embeds = self.word_embedding(input_ids)

    ### YOUR CODE HERE 
    
    pos_ids = self.position_ids[:, :seq_length]
    pos_embeds = self.pos_embedding(pos_ids)

    ### TODO: Use pos_ids to get position embedding from self.pos_embedding into pos_embeds.
    ###       Then, add two embeddings together; then apply dropout and return.
    ### YOUR CODE HERE
    embeds = input_embeds + pos_embeds
    embeds = self.embed_dropout(embeds)
    return embeds

  def encode(self, hidden_states, attention_mask):
    extended_attention_mask = get_extended_attention_mask(attention_mask, self.dtype)
    for layer in self.quadapter_layers:
        hidden_states = layer(hidden_states, extended_attention_mask)
    return hidden_states

  def forward(self, input_ids, attention_mask):
    """
    input_ids: [batch_size, seq_len], seq_len is the max length of the batch
    attention_mask: same size as input_ids, 1 represents non-padding tokens, 0 represents padding tokens
    """
    # Get the embedding for each input token.
    embedding_output = self.embed(input_ids=input_ids)

    # Feed to a transformer (a stack of GPTLayers).
    sequence_output = self.encode(embedding_output, attention_mask=attention_mask)
    sequence_output = self.final_layer_norm(sequence_output)

    # Get the hidden state of the final token.
    last_non_pad_idx = attention_mask.sum(dim=1) - 1  # Subtract 1 to get last index
    last_token = sequence_output[torch.arange(sequence_output.shape[0]), last_non_pad_idx]

    return {'last_hidden_state': sequence_output, 'last_token': last_token}

  def hidden_state_to_token(self, hidden_state):
    """
    GPT-2 uses weight tying with the input word embeddings. The logits are the dot product between output hidden states
    and the word embedding weights:

      return hidden_state(s) * E^T
    """
    ### YOUR CODE HERE
    return torch.matmul(hidden_state, self.word_embedding.weight.T)

  @classmethod
  def from_pretrained(cls, model='gpt2', d=768, l=12, num_heads=12):
    gpt_model = GPT2Model.from_pretrained(model).eval()
    our_model = QuadapterModel(GPT2Config(hidden_size=d, num_hidden_layers=l,num_attention_heads=num_heads), gpt_model).eval()

    return our_model
