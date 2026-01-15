from torch import nn

import torch
import torch.nn.functional as F
from torch.autograd import Function

from modules.attention import CausalSelfAttention

class my_round_func(nn.Module):
  def forward(ctx, input):
     ctx.input = input
     return torch.round(input)
  
  def backward(ctx, grad_output):
     grad_input = grad_output.clone()
     return grad_input
  

class Quantizer(nn.Module):
   def __init__(self, bit_depth=8, learning=False):
      super().__init__()

      self.bit_depth = bit_depth
      self.two_pow_bit_depth_minus_one = (2 ** self.bit_depth) - 1

      self.theta_min = nn.Parameter(torch.tensor([0.]))
      self.theta_max = nn.Parameter(torch.tensor([1.]))

      self.theta_min.requires_grad = learning
      self.theta_max.requires_grad = learning
      self.my_round_func = my_round_func()
    
#   def round(self, input):
#      output = torch.round(input)
#      output = output.to(torch.int8)
#      return output
      

   def forward(self, input, dynamic):
       if dynamic:
          self.theta_min = nn.Parameter(torch.min(input))
          self.theta_max = nn.Parameter(torch.max(input))

       s = (self.theta_max - self.theta_min) / self.two_pow_bit_depth_minus_one
       o = self.my_round_func(-self.theta_min / s)
       output = self.my_round_func(input / s + o)
       output = torch.clamp(output, 0, self.two_pow_bit_depth_minus_one)
       output -= o
       output *= s

       return output


class QuadapterLayer_LayerNormPlusLinear(nn.Module):

    def __init__(self, layer_norm, dense):
        super().__init__()

        self.W1 = nn.Parameter(layer_norm.weight)
        self.b1 = nn.Parameter(layer_norm.bias)

        self.A = nn.Parameter(torch.ones(self.W1.shape[0]))
        self.A.requires_grad = False

        self.W2 = nn.Parameter(dense.weight)
        self.b2 = nn.Parameter(dense.bias)

        self.Q1 = Quantizer(bit_depth=8, learning=False)
        self.Qa = Quantizer(bit_depth=8, learning=False)
        self.Q2 = Quantizer(bit_depth=8, learning=False)


    def forward(self, inputs, dynamic=True):
        W1_prime = self.A * self.W1
        quantized_W1_prime = self.Q1(W1_prime, dynamic=dynamic)
        inputs_times_W1_prime = quantized_W1_prime * inputs

        add_A_b1 = inputs_times_W1_prime + (self.A * self.b1)
        Qa_step = self.Qa(add_A_b1, dynamic=dynamic)

        W2_prime = self.W2 * (1 / self.A)
        quantized_W2_prime = self.Q2(W2_prime, dynamic=dynamic)

        final = torch.matmul(Qa_step, quantized_W2_prime.T) + self.b2
        return final
        
        


class QuadapterLayer(nn.Module):
  def __init__(self, config, gpt2_layer):
    super().__init__()

    self.attention_layer_norm = gpt2_layer.attention_layer_norm
    # Multi-head attention.
    self.self_attention = gpt2_layer.self_attention

    # Add-norm for multi-head attention.
    self.attention_dense = gpt2_layer.attention_dense  
    self.attention_dropout = nn.Dropout(config.hidden_dropout_prob)

    ###########
    # out_layer_norm + interm_dense are subsumed by a quadapter layer
    ###########
    #self.out_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    # Feed forward.
    #self.interm_dense = nn.Linear(config.hidden_size, config.intermediate_size)
    self.quadapter_layerNormPlusMLP = QuadapterLayer_LayerNormPlusLinear(gpt2_layer.out_layer_norm, gpt2_layer.interm_dense)

    self.interm_af = F.gelu

    # Add-norm for feed forward.
    self.out_dense = gpt2_layer.out_dense
    self.out_dropout = nn.Dropout(config.hidden_dropout_prob)

  def add(self, input, output, dense_layer, dropout):
    """
    TODO: Implement this helper method for the forward function.
      - This function is applied after the multi-head attention layer as well as after the feed forward layer.
      - GPT-2 layer applies dropout to the transformed output of each sub-layer,
        before it is added to the sub-layer input. WE DO NOT APPLY THE LAYER NORM
        IN THIS FUNCTION.
    """
    ### YOUR CODE HERE
    transform = dense_layer(output)

    dropout_output = dropout(transform)
    return dropout_output + input


  def forward(self, hidden_states, attention_mask, dynamic=True):
    """
    TODO: Implement the forward pass. Some key points to consider:
           - A multi-head attention layer (CausalSelfAttention) that computes self-attention based on masked inputs.
           - Layer normalization applied *before* the attention layer and feed-forward layer.
           - Apply dropout, residual connection, and layer normalization according to the plot in the assignment. (Use self.add)
           - A feed-forward layer that applies transformations to further refine the hidden states.
    """
    normalized_hidden_states = self.attention_layer_norm(hidden_states)
    post_attention = self.self_attention(normalized_hidden_states, attention_mask)
    post_add = self.add(hidden_states, post_attention, self.attention_dense, self.attention_dropout)
    #normalized_post_add = self.out_layer_norm(post_add)
    #post_interm_dense = self.interm_dense(normalized_post_add)
    post_interm_dense = self.quadapter_layerNormPlusMLP(post_add, dynamic=dynamic)  # call the quadapter
    gelu = self.interm_af(post_interm_dense)
    self.final_output = self.add(post_add, gelu, self.out_dense, self.out_dropout)

    return self.final_output
    ### YOUR CODE HERE
