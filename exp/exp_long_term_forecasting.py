from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer
from transformers import AutoConfig, AutoModel, AutoTokenizer,LlamaForCausalLM
import os
import time
import warnings
import numpy as np
from layers.DatePriorEmbedding import DatePriorEmbedding, FutureDatePriorEmbedding
from layers.ProbabilisticForecastHead import GaussianForecastHead, ResidualGaussianForecastHead, gaussian_nll_loss
from layers.ConditionalFlow import ConditionalRealNVPFlow, FlowConditionProjector, flow_nll_loss

def norm(input_emb):
    input_emb=input_emb- input_emb.mean(1, keepdim=True).detach()
    input_emb=input_emb/torch.sqrt(
        torch.var(input_emb, dim=1, keepdim=True, unbiased=False) + 1e-5)
   
    return input_emb
class MLP(nn.Module):
    def __init__(self, layer_sizes, dropout_rate=0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_rate)  
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:  
                x = F.relu(x)
                x = self.dropout(x)  
        return x
warnings.filterwarnings('ignore')





class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        args.task_name = 'long_term_forecast'
        super(Exp_Long_Term_Forecast, self).__init__(args)
        configs=args
        self.text_path=configs.text_path
        self.prompt_weight=configs.prompt_weight
        self.attribute="final_sum"
        self.type_tag=configs.type_tag
        self.text_len=configs.text_len
        self.d_llm = configs.llm_dim
        self.pred_len=configs.pred_len
        self.text_embedding_dim = configs.text_emb
        self.pool_type=configs.pool_type
        self.use_fullmodel=configs.use_fullmodel
        self.hug_token=configs.huggingface_token
        mlp_sizes=[self.d_llm,int(self.d_llm/8),self.text_embedding_dim]
        self.Doc2Vec=False
        if mlp_sizes is not None:
            # self.mlp = MLP(mlp_sizes,dropout_rate=0.3)
            self.mlp = nn.Sequential(
                nn.Linear(mlp_sizes[0], mlp_sizes[1]),
                nn.ReLU(),
                nn.Linear(mlp_sizes[1], mlp_sizes[2]),
                nn.ReLU(),
                nn.Dropout(0.3)
            )

            # print number of parameters of self.model
            num_params = sum(p.numel() for p in self.model.parameters())
            print(f'Number of parameters in TS model: {num_params}')
            # print number of parameters of self.mlp
            num_params_mlp = sum(p.numel() for p in self.mlp.parameters())
            print(f'Number of parameters in MLP: {num_params_mlp}')
            print(f'Total number of parameters: {num_params + num_params_mlp}')
        else:
            self.mlp = None
        mlp_sizes2=[self.text_embedding_dim+self.args.pred_len,self.args.pred_len]
        if mlp_sizes2 is not None:
            self.mlp_proj = MLP(mlp_sizes2,dropout_rate=0.3)

        self.language_to_time_series_projection = nn.Sequential(
            nn.Linear(self.d_llm, 12),
            nn.ReLU()
        ).cuda()

        if configs.llm_model == 'Doc2Vec':
            print('Cannot using Doc2Vec')
            print("Training Doc2Vec model")
            raise Exception('Doc2Vec model is not supported')
        else:
            if configs.llm_model == 'LLAMA2':
                self.llama_config = LlamaConfig.from_pretrained('huggyllama/llama-7b')
                self.llama_config.num_hidden_layers = configs.llm_layers
                self.llama_config.output_attentions = True
                self.llama_config.output_hidden_states = True
                try:
                    self.llm_model = LlamaModel.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.llama_config,
                        # load_in_4bit=True
                    )
                # except EnvironmentError:  # downloads model from HF is not already done
                except:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = LlamaModel.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.llama_config,
                        # load_in_4bit=True
                    )
                try:
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                # except EnvironmentError:  # downloads the tokenizer from HF if not already done
                except:  # downloads model from HF is not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'LLAMA3':
                # Automatically load the configuration, model, and tokenizer for LLaMA-3-8B
                llama3_path = "meta-llama/Meta-Llama-3-8B-Instruct"
                cache_path = "./"

                # Load the configuration with custom adjustments
                self.config =  LlamaConfig.from_pretrained(llama3_path,token=self.hug_token,cache_dir=cache_path)

                self.config.num_hidden_layers = configs.llm_layers
                self.config.output_attentions = True
                self.config.output_hidden_states = True

                self.llm_model  = LlamaModel.from_pretrained(
                    llama3_path,
                    config=self.config,
                    token=self.hug_token,cache_dir=cache_path
                )
                self.tokenizer = AutoTokenizer.from_pretrained(llama3_path,use_auth_token=self.hug_token,cache_dir=cache_path)
            elif configs.llm_model == 'GPT2':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )

                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'GPT2M':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2-medium')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )
                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'GPT2L':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2-large')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )
                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'GPT2XL':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2-xl')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )

                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'BERT':
                self.bert_config = BertConfig.from_pretrained('google-bert/bert-base-uncased')

                self.bert_config.num_hidden_layers = configs.llm_layers
                self.bert_config.output_attentions = True
                self.bert_config.output_hidden_states = True
                try:
                    self.llm_model = BertModel.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.bert_config,
                    )
                # except EnvironmentError:  # downloads model from HF is not already done
                except:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = BertModel.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.bert_config,
                    )

                try:
                    self.tokenizer = BertTokenizer.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                # except EnvironmentError:  # downloads the tokenizer from HF if not already done
                except:  # downloads model from HF is not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = BertTokenizer.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            
            else:
                raise Exception('LLM model is not defined')

            if self.tokenizer.eos_token:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                pad_token = '[PAD]'
                self.tokenizer.add_special_tokens({'pad_token': pad_token})
                self.tokenizer.pad_token = pad_token

            for param in self.llm_model.parameters():
                param.requires_grad = False
            self.llm_model=self.llm_model.to(self.device)
        if args.init_method == 'uniform':
            self.weight1 = nn.Embedding(1, self.args.pred_len)
            self.weight2 = nn.Embedding(1, self.args.pred_len)
            nn.init.uniform_(self.weight1.weight)
            nn.init.uniform_(self.weight2.weight)
            self.weight1.weight.requires_grad = True
            self.weight2.weight.requires_grad = True
        elif args.init_method == 'normal':
            self.weight1 = nn.Embedding(1, self.args.pred_len)
            self.weight2 = nn.Embedding(1, self.args.pred_len)
            nn.init.normal_(self.weight1.weight)
            nn.init.normal_(self.weight2.weight)
            self.weight1.weight.requires_grad = True
            self.weight2.weight.requires_grad = True
        else:
            raise ValueError('Unsupported initialization method')
        
        self.mlp=self.mlp.to(self.device)
        self.mlp_proj=self.mlp_proj.to(self.device)
        self.learning_rate2=1e-2
        self.learning_rate3=1e-3
        self._shape_debug_printed = False
        self._flow_debug_printed = False
        self._init_date_prob_modules()

    def _base_model(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _init_date_prob_modules(self):
        base_model = self._base_model()
        self.date_prior_dim = 8
        self.forecast_c_out = self.args.c_out
        if self.args.use_date_prior:
            base_model.date_prior_embedding = DatePriorEmbedding(
                input_dim=self.date_prior_dim,
                d_model=self.args.date_embed_dim,
                dropout=self.args.dropout,
            ).to(self.device)
            base_model.date_residual_projector = nn.Linear(
                self.args.date_embed_dim,
                self.args.pred_len * self.forecast_c_out,
            ).to(self.device)
        if self.args.use_prob_head:
            prob_condition_dim = self.args.d_model
            if self.args.use_date_prior:
                base_model.future_date_prior_embedding = FutureDatePriorEmbedding(
                    input_dim=self.date_prior_dim,
                    d_model=self.args.date_embed_dim,
                    dropout=self.args.dropout,
                ).to(self.device)
                prob_condition_dim += self.args.date_embed_dim
            base_model.residual_gaussian_head = ResidualGaussianForecastHead(
                condition_dim=prob_condition_dim,
                pred_len=self.args.pred_len,
                c_out=self.forecast_c_out,
                min_logvar=self.args.min_logvar,
                max_logvar=self.args.max_logvar,
                hidden_dim=self.args.flow_hidden_dim,
                dropout=self.args.dropout,
            ).to(self.device)
        if self.args.use_flow_head:
            cond_dim = self.args.date_embed_dim
            flow_cond_input_dim = self.args.pred_len * self.forecast_c_out + self.text_embedding_dim + cond_dim
            base_model.flow_condition_projector = FlowConditionProjector(
                input_dim=flow_cond_input_dim,
                d_model=self.args.d_model,
                hidden_dim=self.args.flow_hidden_dim,
                dropout=self.args.dropout,
            ).to(self.device)
            base_model.conditional_flow = ConditionalRealNVPFlow(
                pred_len=self.args.pred_len,
                c_out=self.forecast_c_out,
                cond_dim=self.args.d_model,
                flow_layers=self.args.flow_layers,
                hidden_dim=self.args.flow_hidden_dim,
            ).to(self.device)

    def _unpack_batch(self, batch):
        if len(batch) == 7:
            batch_x, batch_y, batch_x_mark, batch_y_mark, index, date_prior_hist, date_prior_future = batch
        else:
            batch_x, batch_y, batch_x_mark, batch_y_mark, index = batch
            date_prior_hist, date_prior_future = None, None
        return batch_x, batch_y, batch_x_mark, batch_y_mark, index, date_prior_hist, date_prior_future

    def _get_date_emb(self, date_prior_hist, date_prior_future, batch_size=None, dtype=None):
        if date_prior_hist is None or date_prior_future is None:
            if batch_size is None:
                return None
            return torch.zeros(
                batch_size,
                self.args.date_embed_dim,
                device=self.device,
                dtype=dtype if dtype is not None else torch.float32,
            )

        base_model = self._base_model()
        date_prior_hist = date_prior_hist.float().to(self.device)
        date_prior_future = date_prior_future.float().to(self.device)
        hist_emb = base_model.date_prior_embedding(date_prior_hist)
        future_emb = base_model.date_prior_embedding(date_prior_future)
        return 0.5 * (hist_emb + future_emb)

    def _get_future_date_context(self, date_prior_future):
        if not self.args.use_date_prior or date_prior_future is None:
            return None
        future_emb = self._base_model().future_date_prior_embedding(
            date_prior_future.float().to(self.device)
        )
        return future_emb.mean(dim=1)

    def _inject_date_prior(self, forecast, date_prior_hist, date_prior_future):
        if not self.args.use_date_prior:
            return forecast, None
        if date_prior_hist is None or date_prior_future is None:
            raise ValueError('use_date_prior=True requires date_prior_hist/date_prior_future from the dataset')

        base_model = self._base_model()
        date_emb = self._get_date_emb(date_prior_hist, date_prior_future)
        date_residual = base_model.date_residual_projector(date_emb)
        date_residual = date_residual.view(forecast.shape[0], self.args.pred_len, self.forecast_c_out)
        date_residual = date_residual[:, :, :forecast.shape[-1]]
        return forecast + self.args.date_alpha * date_residual, date_emb

    def _apply_prob_head(self, y_base, ts_context, date_prior_future):
        if not self.args.use_prob_head:
            return {
                'pred': y_base,
                'base': y_base,
                'delta_mu': None,
                'log_var': None,
                'date_context': None,
            }
        date_context = self._get_future_date_context(date_prior_future)
        if date_context is None and self.args.use_date_prior:
            date_context = torch.zeros(
                y_base.shape[0],
                self.args.date_embed_dim,
                device=y_base.device,
                dtype=y_base.dtype,
            )
        if date_context is not None:
            condition = torch.cat([ts_context, date_context], dim=-1)
        else:
            condition = ts_context
        delta_mu, log_var = self._base_model().residual_gaussian_head(condition)
        delta_mu = delta_mu[:, :, :y_base.shape[-1]]
        log_var = log_var[:, :, :y_base.shape[-1]]
        pred = y_base + self.args.date_alpha * delta_mu
        return {
            'pred': pred,
            'base': y_base,
            'delta_mu': delta_mu,
            'log_var': log_var,
            'date_context': date_context,
        }

    def _compute_forecast_loss(self, criterion, y_true, mu, log_var):
        mse_loss = criterion(mu, y_true)
        if not self.args.use_prob_head:
            return mse_loss, mse_loss, None
        nll_loss = gaussian_nll_loss(
            y_true,
            mu,
            log_var,
            min_logvar=self.args.min_logvar,
            max_logvar=self.args.max_logvar,
        )
        loss = self.args.prob_loss_weight * nll_loss + self.args.mse_loss_weight * mse_loss
        return loss, mse_loss, nll_loss

    def _build_flow_cond(self, mu_base, text_emb, date_emb):
        if not self.args.use_flow_head:
            return None
        if date_emb is None:
            date_emb = torch.zeros(
                mu_base.shape[0],
                self.args.date_embed_dim,
                device=mu_base.device,
                dtype=mu_base.dtype,
            )
        mu_for_cond = mu_base.detach() if self.args.flow_detach_mu else mu_base
        mu_flat = mu_for_cond.reshape(mu_base.shape[0], -1)
        return self._base_model().flow_condition_projector(mu_flat, text_emb, date_emb)

    def _compute_total_loss(self, criterion, y_true, forecast_dict):
        mu = forecast_dict['pred']
        log_var = forecast_dict.get('log_var')
        cond = forecast_dict.get('cond')
        mse_loss = criterion(mu, y_true)
        gaussian_loss = None
        residual_reg = None
        flow_loss = None
        z = None
        log_det = None

        if self.args.use_prob_head:
            gaussian_loss = gaussian_nll_loss(
                y_true,
                mu,
                log_var,
                min_logvar=self.args.min_logvar,
                max_logvar=self.args.max_logvar,
            )
            residual_reg = torch.mean(forecast_dict['delta_mu'] ** 2)

        if self.args.use_flow_head:
            residual_base = mu.detach() if self.args.flow_detach_mu else mu
            residual = y_true - residual_base if self.args.flow_on_residual else y_true
            flow_loss, z, log_det = flow_nll_loss(residual, cond, forecast_dict['flow'])
            loss = self.args.mse_loss_weight * mse_loss + self.args.flow_loss_weight * flow_loss
            if gaussian_loss is not None:
                loss = loss + self.args.gaussian_loss_weight * gaussian_loss
        elif self.args.use_prob_head:
            loss = (
                self.args.mse_loss_weight * mse_loss
                + self.args.prob_loss_weight * gaussian_loss
                + 0.001 * residual_reg
            )
            residual = None
        else:
            loss = mse_loss
            residual = None

        loss_info = {
            'loss': loss,
            'mse_loss': mse_loss,
            'gaussian_loss': gaussian_loss,
            'residual_reg': residual_reg,
            'flow_loss': flow_loss,
            'residual': residual,
            'z': z,
            'log_det': log_det,
        }
        return loss_info

    def _predict_with_flow(self, mu_base, cond):
        if not self.args.use_flow_head:
            return mu_base, None
        flow = self._base_model().conditional_flow
        if self.args.flow_use_zero_sample:
            z = torch.zeros_like(mu_base)
            residual_hat, _ = flow(z, cond, reverse=True)
        else:
            samples = []
            for _ in range(self.args.flow_sample_num):
                z = torch.randn_like(mu_base)
                residual_sample, _ = flow(z, cond, reverse=True)
                samples.append(residual_sample)
            residual_hat = torch.stack(samples, dim=0).mean(dim=0)
        if self.args.flow_on_residual:
            y_pred = mu_base + residual_hat
        else:
            y_pred = residual_hat
        return y_pred, residual_hat

    def _select_final_prediction(self, forecast_dict):
        if self.args.use_prob_head:
            return forecast_dict['pred'], None
        return self._predict_with_flow(forecast_dict['pred'], forecast_dict.get('cond'))

    def _check_finite_or_skip(self, loss_info):
        tensors = [loss_info['loss']]
        if loss_info.get('z') is not None:
            tensors.append(loss_info['z'])
        if loss_info.get('log_det') is not None:
            tensors.append(loss_info['log_det'])
        for tensor in tensors:
            if tensor is not None and not torch.isfinite(tensor).all():
                print('Warning: non-finite flow loss/z/log_det detected; skipping batch')
                return False
        return True

    def _maybe_print_shape_debug(self, batch_x, batch_y, date_prior_future, forecast_dict):
        if self._shape_debug_printed or not (self.args.use_date_prior or self.args.use_prob_head):
            return
        print('Shape check for Residual Conditional Gaussian Head:')
        print('  batch_x:', tuple(batch_x.shape))
        print('  batch_y:', tuple(batch_y.shape))
        print('  date_prior_future:', None if date_prior_future is None else tuple(date_prior_future.shape))
        print('  y_base:', tuple(forecast_dict['base'].shape))
        print('  pred:', tuple(forecast_dict['pred'].shape))
        print('  delta_mu:', None if forecast_dict['delta_mu'] is None else tuple(forecast_dict['delta_mu'].shape))
        print('  log_var:', None if forecast_dict['log_var'] is None else tuple(forecast_dict['log_var'].shape))
        self._shape_debug_printed = True

    def _maybe_print_flow_debug(self, batch_x, batch_y, forecast_dict, loss_info, y_pred):
        if self._flow_debug_printed or not self.args.use_flow_head:
            return
        print('Shape check for Conditional Flow Head:')
        print('  batch_x:', tuple(batch_x.shape))
        print('  batch_y:', tuple(batch_y.shape))
        print('  mu_base:', tuple(forecast_dict['base'].shape))
        print('  cond:', tuple(forecast_dict['cond'].shape))
        print('  residual:', tuple(loss_info['residual'].shape))
        print('  z:', tuple(loss_info['z'].shape))
        print('  log_det:', tuple(loss_info['log_det'].shape))
        print('  flow_nll:', float(loss_info['flow_loss'].detach().cpu()))
        print('  mse_loss:', float(loss_info['mse_loss'].detach().cpu()))
        print('  total_loss:', float(loss_info['loss'].detach().cpu()))
        print('  y_pred:', tuple(y_pred.shape))
        self._flow_debug_printed = True

    def _forecast_with_optional_heads(
        self,
        batch_x,
        batch_y,
        batch_x_mark,
        batch_y_mark,
        prompt_emb,
        prior_y,
        date_prior_hist=None,
        date_prior_future=None,
        detach_inputs=False,
    ):
        batch_size = batch_x.shape[0]
        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

        batch_x = torch.cat([batch_x, prompt_emb], dim=-1)
        text_dec_inp = torch.zeros(
            (batch_size, self.args.pred_len, self.text_embedding_dim),
            device=self.device,
        )
        text_dec_inp = torch.cat([prompt_emb[:, :self.args.label_len, :], text_dec_inp], dim=1).float()
        dec_inp = torch.cat([dec_inp, text_dec_inp], dim=-1)
        if detach_inputs:
            batch_x = batch_x.detach()
            dec_inp = dec_inp.detach()

        want_context = self.args.use_prob_head
        ts_context = None
        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                if want_context:
                    outputs, ts_context = self.model(
                        batch_x, batch_x_mark, dec_inp, batch_y_mark, return_context=True
                    )
                elif self.args.output_attention:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        else:
            if want_context:
                outputs, ts_context = self.model(
                    batch_x, batch_x_mark, dec_inp, batch_y_mark, return_context=True
                )
            elif self.args.output_attention:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

        f_dim = -1 if self.args.features == 'MS' else 0
        outputs = outputs[:, -self.args.pred_len:, f_dim:]
        outputs = outputs[:, :, 0].unsqueeze(-1)
        y_base = (1 - self.prompt_weight) * outputs + self.prompt_weight * prior_y
        if self.args.use_date_prior and not self.args.use_prob_head:
            y_base, date_emb = self._inject_date_prior(y_base, date_prior_hist, date_prior_future)
        else:
            date_emb = None
        if ts_context is None:
            ts_context = y_base.reshape(y_base.shape[0], -1)
        prob_outputs = self._apply_prob_head(y_base, ts_context, date_prior_future)
        if date_emb is None and self.args.use_flow_head:
            date_emb = self._get_date_emb(
                date_prior_hist,
                date_prior_future,
                batch_size=y_base.shape[0],
                dtype=y_base.dtype,
            )
        text_cond = prompt_emb.mean(dim=1)
        cond = self._build_flow_cond(prob_outputs['pred'], text_cond, date_emb)
        forecast_dict = {
            'pred': prob_outputs['pred'],
            'base': prob_outputs['base'],
            'mu': prob_outputs['pred'],
            'delta_mu': prob_outputs['delta_mu'],
            'log_var': prob_outputs['log_var'],
            'cond': cond,
            'flow': self._base_model().conditional_flow if self.args.use_flow_head else None,
        }
        self._maybe_print_shape_debug(batch_x, batch_y, date_prior_future, forecast_dict)
        return forecast_dict, batch_x, f_dim
    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag, self.llm_model, self.tokenizer)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim
    def _select_optimizer_mlp(self):
        model_optim = optim.Adam(self.mlp.parameters(), lr=self.args.learning_rate2)
        return model_optim
    def _select_optimizer_proj(self):
        model_optim = optim.Adam(self.mlp_proj.parameters(), lr=self.args.learning_rate3)
        return model_optim
    def _select_optimizer_weight(self):
        model_optim = optim.Adam([{'params': self.weight1.parameters()},
                              {'params': self.weight2.parameters()}], lr=self.args.learning_rate_weight)
        return model_optim
    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion, all_metric=False):
        total_loss = []
        if all_metric:
            total_mae = []
            total_mse = []
            total_rmse = []
            total_mape = []
            total_mspe = []
        self.model.eval()
        self.mlp.eval()
        self.mlp_proj.eval()
        with torch.no_grad():
            total_nll = []
            total_flow_nll = []
            for i, batch in enumerate(vali_loader):
                batch_x, batch_y, batch_x_mark, batch_y_mark, index, date_prior_hist, date_prior_future = self._unpack_batch(batch)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                prior_y=torch.from_numpy(vali_data.get_prior_y(index)).float().to(self.device)
                
                batch_text_embeddings = vali_data.get_text_embeddings(index)

                prompt_emb = self.mlp(batch_text_embeddings)

                forecast_dict, _, f_dim = self._forecast_with_optional_heads(
                    batch_x=batch_x,
                    batch_y=batch_y.to(self.device),
                    batch_x_mark=batch_x_mark,
                    batch_y_mark=batch_y_mark,
                    prompt_emb=prompt_emb,
                    prior_y=prior_y,
                    date_prior_hist=date_prior_hist,
                    date_prior_future=date_prior_future,
                )

                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                loss_info = self._compute_total_loss(criterion, batch_y, forecast_dict)
                if not self._check_finite_or_skip(loss_info):
                    continue
                y_pred, _ = self._select_final_prediction(forecast_dict)
                pred = y_pred.detach().cpu()
                true = batch_y.detach().cpu()
                if all_metric:
                    mae, mse, rmse, mape, mspe = metric(np.array(pred), np.array(true))
                    total_mae.append(mae)
                    total_mse.append(mse)
                    total_rmse.append(rmse)
                    total_mape.append(mape)
                    total_mspe.append(mspe)
                if loss_info['gaussian_loss'] is not None:
                    total_nll.append(loss_info['gaussian_loss'].item())
                if loss_info['flow_loss'] is not None:
                    total_flow_nll.append(loss_info['flow_loss'].item())

                total_loss.append(loss_info['loss'].item())
        total_loss = np.average(total_loss)
        self._last_nll_loss = np.average(total_nll) if len(total_nll) > 0 else None
        self._last_flow_nll_loss = np.average(total_flow_nll) if len(total_flow_nll) > 0 else None
        self.model.train()
        self.mlp.train()
        self.mlp_proj.train()
        if all_metric:
            total_mae = np.average(total_mae)
            total_mse = np.average(total_mse)
            total_rmse = np.average(total_rmse)
            total_mape = np.average(total_mape)
            total_mspe = np.average(total_mspe)
            if self.args.use_flow_head:
                return total_loss, total_mae, total_mse, total_rmse, total_mape, total_mspe, self._last_nll_loss, self._last_flow_nll_loss
            if self.args.use_prob_head:
                return total_loss, total_mae, total_mse, total_rmse, total_mape, total_mspe, self._last_nll_loss
            return total_loss, total_mae, total_mse, total_rmse, total_mape, total_mspe
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        model_optim_mlp = self._select_optimizer_mlp()
        model_optim_proj = self._select_optimizer_proj()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            self.mlp.train()
            self.mlp_proj.train()
            epoch_time = time.time()
            for i, batch in enumerate(train_loader):
                batch_x, batch_y, batch_x_mark, batch_y_mark, index, date_prior_hist, date_prior_future = self._unpack_batch(batch)
                iter_count += 1
                model_optim.zero_grad()
                model_optim_mlp.zero_grad()
                model_optim_proj.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                prior_y=torch.from_numpy(train_data.get_prior_y(index)).float().to(self.device)
                
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                batch_text_embeddings = train_data.get_text_embeddings(index)

                prompt_emb = self.mlp(batch_text_embeddings) 

                forecast_dict, model_batch_x, f_dim = self._forecast_with_optional_heads(
                    batch_x=batch_x,
                    batch_y=batch_y,
                    batch_x_mark=batch_x_mark,
                    batch_y_mark=batch_y_mark,
                    prompt_emb=prompt_emb,
                    prior_y=prior_y,
                    date_prior_hist=date_prior_hist,
                    date_prior_future=date_prior_future,
                    detach_inputs=True,
                )

                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                loss_info = self._compute_total_loss(criterion, batch_y, forecast_dict)
                if not self._check_finite_or_skip(loss_info):
                    continue
                y_pred, _ = self._select_final_prediction(forecast_dict)
                self._maybe_print_flow_debug(model_batch_x, batch_y, forecast_dict, loss_info, y_pred)
                loss = loss_info['loss']
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(model_optim)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    model_optim.step()
                    model_optim_mlp.step()
                    model_optim_proj.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_metrics = self.vali(test_data, test_loader, criterion, all_metric=True)
            if self.args.use_flow_head:
                test_loss, test_mae, _, _, _, _, test_nll, test_flow_nll = test_metrics
            elif self.args.use_prob_head:
                test_loss, test_mae, _, _, _, _, test_nll = test_metrics
                test_flow_nll = None
            else:
                test_loss, test_mae, _, _, _, _ = test_metrics
                test_nll = None
                test_flow_nll = None

            if self.args.use_flow_head:
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f} Test MAE: {5:.7f} Test Flow NLL: {6:.7f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, test_loss, test_mae, test_flow_nll))
            elif self.args.use_prob_head:
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f} Test MAE: {5:.7f} Test NLL: {6:.7f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, test_loss, test_mae, test_nll))
            else:
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss (MSE): {4:.7f} Test MAE: {5:.7f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, test_loss, test_mae))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        pred_log_vars = []
        pred_sigmas = []
        mu_bases = []
        residual_hats = []
        flow_nlls = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        self.mlp.eval()
        self.mlp_proj.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                batch_x, batch_y, batch_x_mark, batch_y_mark, index, date_prior_hist, date_prior_future = self._unpack_batch(batch)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                prior_y=torch.from_numpy(test_data.get_prior_y(index)).float().to(self.device)
                
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                batch_text=test_data.get_text(index)
                batch_text_flattened = batch_text_flattened = batch_text.reshape(-1).tolist()
                if self.Doc2Vec==False:
                    tokenized_output = self.tokenizer(
                        batch_text_flattened,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=256
                    )
                    language_max_len = tokenized_output['input_ids'].shape[1]
                    batch_size = batch_x.shape[0]
                    input_ids = tokenized_output['input_ids'].view(batch_size, self.args.seq_len, language_max_len).to(self.device)
                    attn_mask = tokenized_output['attention_mask'].view(batch_size, self.args.seq_len, language_max_len).to(self.device)
                    prompt_embeddings = self.llm_model.get_input_embeddings()(input_ids)

                else:
                    prompt = batch_text
                    prompt_embeddings = torch.tensor([self.text_model.infer_vector(text) for text in prompt]).to(self.device)
                if self.use_fullmodel:
                    prompt_emb =self.llm_model(inputs_embeds=prompt_embeddings).last_hidden_state
                else:
                    prompt_emb=prompt_embeddings

                if self.Doc2Vec == False:
                    # Expand attn_mask to match prompt_emb dimensions
                    expanded_mask = attn_mask.unsqueeze(-1).expand_as(prompt_emb)

                    if self.pool_type == "avg":
                        # Mask the embeddings by setting padded tokens to 0
                        masked_emb = prompt_emb * expanded_mask
                        valid_counts = expanded_mask.sum(dim=2, keepdim=True).clamp(min=1)
                        pooled_emb = masked_emb.sum(dim=2) / valid_counts.squeeze(2)
                        prompt_emb = pooled_emb

                    elif self.pool_type == "max":
                        # Mask the embeddings by setting padded tokens to a very small value
                        masked_emb = prompt_emb.masked_fill(expanded_mask == 0, float('-inf'))
                        pooled_emb, _ = masked_emb.max(dim=2)
                        prompt_emb = pooled_emb

                    elif self.pool_type == "min":
                        # Mask the embeddings by setting padded tokens to a very large value
                        masked_emb = prompt_emb.masked_fill(expanded_mask == 0, float('inf'))
                        pooled_emb, _ = masked_emb.min(dim=2)
                        prompt_emb = pooled_emb
                else:
                    prompt_emb = prompt_emb
                    
                prompt_emb = self.mlp(prompt_emb)  

                forecast_dict, model_batch_x, f_dim = self._forecast_with_optional_heads(
                    batch_x=batch_x,
                    batch_y=batch_y,
                    batch_x_mark=batch_x_mark,
                    batch_y_mark=batch_y_mark,
                    prompt_emb=prompt_emb,
                    prior_y=prior_y,
                    date_prior_hist=date_prior_hist,
                    date_prior_future=date_prior_future,
                    detach_inputs=True,
                )
                
                target_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                y_pred, residual_hat = self._select_final_prediction(forecast_dict)
                if self.args.use_flow_head:
                    loss_info = self._compute_total_loss(criterion=nn.MSELoss(), y_true=target_y, forecast_dict=forecast_dict)
                    if not self._check_finite_or_skip(loss_info):
                        continue
                    if loss_info['flow_loss'] is not None:
                        flow_nlls.append(loss_info['flow_loss'].detach().cpu().item())
                outputs = y_pred.detach().cpu().numpy()
                mu_base_np = forecast_dict['base'].detach().cpu().numpy()
                residual_hat_np = None if residual_hat is None else residual_hat.detach().cpu().numpy()
                if forecast_dict['log_var'] is not None:
                    log_var_np = forecast_dict['log_var'].detach().cpu().numpy()
                    sigma_np = np.exp(0.5 * log_var_np)
                    pred_log_vars.append(log_var_np)
                    pred_sigmas.append(sigma_np)
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    mu_base_np = test_data.inverse_transform(mu_base_np.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)
        
                outputs = outputs[:, :, f_dim:]
                mu_base_np = mu_base_np[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]
                if residual_hat_np is not None:
                    residual_hat_np = outputs - mu_base_np

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                mu_bases.append(mu_base_np)
                if residual_hat_np is not None:
                    residual_hats.append(residual_hat_np)
                if i % 20 == 0:
                    input = model_batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.array(preds)
        trues = np.array(trues)
        mu_bases = np.array(mu_bases)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        mu_bases = mu_bases.reshape(-1, mu_bases.shape[-2], mu_bases.shape[-1])
        print('test shape:', preds.shape, trues.shape)
        if self.args.use_prob_head:
            pred_log_vars = np.array(pred_log_vars)
            pred_sigmas = np.array(pred_sigmas)
            pred_log_vars = pred_log_vars.reshape(-1, pred_log_vars.shape[-2], pred_log_vars.shape[-1])
            pred_sigmas = pred_sigmas.reshape(-1, pred_sigmas.shape[-2], pred_sigmas.shape[-1])
        if self.args.use_flow_head and len(residual_hats) > 0:
            residual_hats = np.array(residual_hats)
            residual_hats = residual_hats.reshape(-1, residual_hats.shape[-2], residual_hats.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        # dtw calculation
        
        dtw = -999
            

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        f = open(self.args.save_name, 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, rmse:{}, mape:{}, mspe:{}'.format(mse, mae, rmse, mape, mspe))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        if self.args.use_flow_head:
            np.save(folder_path + 'mu_base.npy', mu_bases)
            np.save(folder_path + 'y_pred.npy', preds)
            if len(residual_hats) > 0:
                np.save(folder_path + 'residual_hat.npy', residual_hats)
            np.save(folder_path + 'flow_nll.npy', np.array(flow_nlls))
        if self.args.use_prob_head:
            nll = gaussian_nll_loss(
                torch.from_numpy(trues).float(),
                torch.from_numpy(preds).float(),
                torch.from_numpy(pred_log_vars).float(),
                min_logvar=self.args.min_logvar,
                max_logvar=self.args.max_logvar,
            ).item()
            print('nll:{}'.format(nll))
            np.save(folder_path + 'pred_mu.npy', preds)
            np.save(folder_path + 'pred_log_var.npy', pred_log_vars)
            np.save(folder_path + 'pred_sigma.npy', pred_sigmas)
            np.save(folder_path + 'metrics_prob.npy', np.array([mae, mse, rmse, mape, mspe, nll]))

        return mse
