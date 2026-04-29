from apex_plus.ir.block import Block
from apex_plus.ir.cells.attention import MQA
from apex_plus.ir.cells.ffn import SwiGLU, SwiMoE
from apex_plus.ir.transformer import Transformer
from apex_plus.models.model import ApexModel


class Qwen3Moe(ApexModel):
    """Qwen3-MoE decoder-only model adapter.

    APEX+ models transformer blocks as attention/FFN task graphs. Qwen3-A3B
    uses grouped-query attention plus routed SwiGLU experts, both of which map
    to existing APEX+ MQA and SwiMoE cells. Heterogeneous dense-only layers are
    intentionally rejected because the current Transformer IR repeats one
    decoder block specification.
    """

    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        moe_intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        num_experts: int,
        topk: int,
        capacity_factor: float = 1.0,
        has_shared_dense_expert: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.num_experts = num_experts
        self.topk = topk
        self.capacity_factor = capacity_factor
        self.has_shared_dense_expert = has_shared_dense_expert

        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}"
            )
        if num_experts <= topk:
            raise ValueError(
                f"num_experts {num_experts} must be larger than topk {topk}."
            )

    @classmethod
    def from_hf(
        cls,
        config,
        num_experts: int,
        topk: int,
        capacity_factor: float,
    ) -> "Qwen3Moe":
        mlp_only_layers = getattr(config, "mlp_only_layers", []) or []
        if mlp_only_layers:
            raise ValueError(
                "Qwen3Moe configs with mlp_only_layers are not representable by "
                "APEX+'s repeated single-decoder-block IR."
            )

        config_num_experts = getattr(config, "num_experts")
        config_topk = getattr(config, "num_experts_per_tok")
        head_size = getattr(
            config,
            "head_dim",
            getattr(config, "hidden_size") // getattr(config, "num_attention_heads"),
        )
        shared_expert_intermediate_size = getattr(
            config, "shared_expert_intermediate_size", 0
        )

        return cls(
            vocab_size=config.vocab_size,
            num_layers=config.num_hidden_layers,
            hidden_size=config.hidden_size,
            intermediate_size=getattr(config, "intermediate_size", 0),
            moe_intermediate_size=config.moe_intermediate_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_size=head_size,
            num_experts=config_num_experts,
            topk=config_topk,
            capacity_factor=capacity_factor,
            has_shared_dense_expert=shared_expert_intermediate_size > 0,
        )

    def to_ir(self) -> Transformer:
        mqa = MQA(
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            self.hidden_size,
        )
        cells = [mqa]
        if self.has_shared_dense_expert and self.intermediate_size > 0:
            cells.append(SwiGLU(self.hidden_size, self.intermediate_size))
        cells.append(
            SwiMoE(
                self.num_experts,
                self.hidden_size,
                self.moe_intermediate_size,
                self.topk,
                self.capacity_factor,
            )
        )
        decoder_block = Block(cells=cells)

        return Transformer.from_blocks(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_encoder_blocks=0,
            encoder_block=None,
            num_decoder_blocks=self.num_layers,
            decoder_block=decoder_block,
        )

    def __repr__(self) -> str:
        return (
            f"Qwen3Moe(vocab_size={self.vocab_size}, "
            f"num_layers={self.num_layers}, "
            f"hidden_size={self.hidden_size}, "
            f"moe_intermediate_size={self.moe_intermediate_size}, "
            f"num_heads={self.num_heads}, "
            f"num_kv_heads={self.num_kv_heads}, "
            f"head_size={self.head_size}, "
            f"num_experts={self.num_experts}, "
            f"topk={self.topk}, "
            f"capacity_factor={self.capacity_factor})"
        )
