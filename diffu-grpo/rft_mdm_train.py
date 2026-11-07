"""RFT baseline entry point: self_distill_train.py with RFTMDMTrainer in place of SelfDistillTrainer."""
from trl import ModelConfig, TrlParser

import self_distill_train
from rft_mdm_trainer import RFTMDMTrainer
from self_distill_train import SelfDistillConfig

# main() builds the trainer via this module-level name
self_distill_train.SelfDistillTrainer = RFTMDMTrainer

if __name__ == "__main__":
    parser = TrlParser((SelfDistillConfig, ModelConfig))
    config, model_config = parser.parse_args_and_config()
    self_distill_train.main(config=config, model_config=model_config)
