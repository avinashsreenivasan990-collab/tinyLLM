import torch
import torch.nn as nn
import torch.nn.functional as F

text = """
Artificial intelligence enables machines to learn patterns from data.
Machine learning is an important branch of artificial intelligence.
Deep learning uses neural networks with multiple processing layers.
A transformer uses attention to examine relationships between tokens.
Attention helps a model identify relevant words in a sequence.
Language models learn by predicting the next token in a sequence.
Students understand machine learning better through practical experiments.
Good data is important for training an accurate language model.
A tokenizer converts text into units that a neural network can process.
An embedding converts every token into a numerical vector.
Positional information helps a transformer understand token order.
Training adjusts the parameters of a neural network.
The loss function measures the difference between prediction and target.
Backpropagation calculates gradients for the model parameters.
An optimizer updates the parameters to reduce prediction error.
A trained language model can generate text from a prompt.
Responsible artificial intelligence should be accurate, fair and safe.
Education helps students use artificial intelligence responsibly.
Small models are useful for learning the foundations of large language models.
A large language model contains many parameters and learns from extensive data.
"""

characters = sorted(list(set(text)))
vocab_size = len(characters)

stoi = {ch: i for i, ch in enumerate(characters)}
itos = {i: ch for ch, i in stoi.items()}

def encode(sentence):
    return [stoi[c] for c in sentence]

def decode(tokens):
    return "".join(itos[i] for i in tokens)

data = torch.tensor(
    encode(text),
    dtype=torch.long
)

print("Vocabulary size:", vocab_size)
print("Number of training tokens:", len(data))
print("Example tokens:", data[:20])
print("Decoded:", decode(data[:20].tolist()))

batch_size = 16
context_length = 32
embedding_dim = 64
num_heads = 4
num_layers = 2
dropout = 0.1
learning_rate = 3e-4
training_steps = 3000

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Training device:", device)

def get_batch():
    starts = torch.randint(
        0,
        len(data) - context_length - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + context_length]
        for i in starts
    ])

    y = torch.stack([
        data[i + 1:i + context_length + 1]
        for i in starts
    ])

    return x.to(device), y.to(device)


class AttentionHead(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(
            embedding_dim,
            head_size,
            bias=False
        )

        self.query = nn.Linear(
            embedding_dim,
            head_size,
            bias=False
        )

        self.value = nn.Linear(
            embedding_dim,
            head_size,
            bias=False
        )

        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(
                    context_length,
                    context_length
                )
            )
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, sequence, channels = x.shape

        K = self.key(x)
        Q = self.query(x)
        V = self.value(x)

        attention_scores = Q @ K.transpose(-2, -1)

        attention_scores = (
            attention_scores *
            K.shape[-1] ** -0.5
        )

        attention_scores = attention_scores.masked_fill(
            self.mask[:sequence, :sequence] == 0,
            float("-inf")
        )

        attention_weights = F.softmax(
            attention_scores,
            dim=-1
        )

        attention_weights = self.dropout(
            attention_weights
        )

        output = attention_weights @ V

        return output


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()

        head_size = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            AttentionHead(head_size)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        outputs = [
            head(x)
            for head in self.heads
        ]

        x = torch.cat(
            outputs,
            dim=-1
        )

        x = self.projection(x)

        return self.dropout(x)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                embedding_dim,
                4 * embedding_dim
            ),
            nn.GELU(),
            nn.Linear(
                4 * embedding_dim,
                embedding_dim
            ),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention()
        self.feed_forward = FeedForward()

        self.layer_norm_1 = nn.LayerNorm(
            embedding_dim
        )

        self.layer_norm_2 = nn.LayerNorm(
            embedding_dim
        )

    def forward(self, x):
        x = x + self.attention(
            self.layer_norm_1(x)
        )

        x = x + self.feed_forward(
            self.layer_norm_2(x)
        )

        return x


class TinyTransformerLM(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

        self.transformer_blocks = nn.Sequential(
            *[
                TransformerBlock()
                for _ in range(num_layers)
            ]
        )

        self.final_layer_norm = nn.LayerNorm(
            embedding_dim
        )

        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, input_tokens, targets=None):
        batch, sequence = input_tokens.shape

        token_embeddings = self.token_embedding(
            input_tokens
        )

        positions = torch.arange(
            sequence,
            device=input_tokens.device
        )

        positional_embeddings = self.position_embedding(
            positions
        )

        x = (
            token_embeddings +
            positional_embeddings
        )

        x = self.transformer_blocks(x)

        x = self.final_layer_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            B, T, V = logits.shape

            logits_for_loss = logits.view(
                B * T,
                V
            )

            targets_for_loss = targets.view(
                B * T
            )

            loss = F.cross_entropy(
                logits_for_loss,
                targets_for_loss
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        tokens,
        max_new_tokens=100,
        temperature=1.0
    ):
        self.eval()

        for _ in range(max_new_tokens):
            tokens_context = tokens[
                :,
                -context_length:
            ]

            logits, _ = self(tokens_context)

            next_token_logits = logits[:, -1, :]

            next_token_logits = (
                next_token_logits / temperature
            )

            probabilities = F.softmax(
                next_token_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            tokens = torch.cat(
                (tokens, next_token),
                dim=1
            )

        return tokens


model = TinyTransformerLM().to(device)

print(model)

number_of_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print(
    f"\nNumber of parameters: "
    f"{number_of_parameters:,}"
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

print("\nStarting training...\n")

model.train()

for step in range(training_steps):

    inputs, targets = get_batch()

    logits, loss = model(
        inputs,
        targets
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    if step % 300 == 0:
        print(
            f"Step {step:4d} | "
            f"Loss = {loss.item():.4f}"
        )

print("\nTraining finished.")

prompt = "science"

prompt_tokens = torch.tensor(
    [encode(prompt)],
    dtype=torch.long,
    device=device
)

generated_tokens = model.generate(
    prompt_tokens,
    max_new_tokens=150,
    temperature=0.8
)

generated_text = decode(
    generated_tokens[0]
    .cpu()
    .tolist()
)

print("\nPROMPT:")
print(prompt)

print("\nGENERATED TEXT:")
print(generated_text)

torch.save(
    model.state_dict(),
    "tiny_transformer1.pt"
)

print("\nModel saved as tiny_transformer1.pt")