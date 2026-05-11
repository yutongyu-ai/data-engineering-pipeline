import torch
import torch.nn as nn
from transformers import BertModel

class BertRatingClassifier(nn.Module):
    """
    Multi-task BERT model:
    - Shared encoder
    - Two classification heads
    """
    def __init__(self, num_type_labels: int):
        super(BertRatingClassifier, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.3)

        # Task-specific heads
        self.rating_classifier = nn.Linear(self.bert.config.hidden_size, num_type_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)

        rating_logits = self.rating_classifier(cls_output)

        return rating_logits

