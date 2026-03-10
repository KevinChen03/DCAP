#build_model.py
import torch
import torch.nn as nn
from pytorch_tcn.tcn import TCN


class MyTCNModel(nn.Module):
    """
   TCN网络和线性层
    """

    def __init__(self, input_size: int, output_size: int, num_channels: list, kernel_size: int, dropout: float):

        super(MyTCNModel, self).__init__()
        # TCN模块
        self.tcn = TCN(
            num_inputs=input_size,
            num_channels=num_channels,
            kernel_size=kernel_size,
            dropout=dropout
        )
        # 线性层，将TCN的输出映射到预测值
        self.linear = nn.Linear(num_channels[-1], output_size)

        self.init_weights()

    def init_weights(self):
        # 对线性层使用一个标准的初始化方法
        self.linear.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        定义模型的前向传播逻辑。

        Args:
            x (torch.Tensor): 输入张量，维度应为 (batch_size, sequence_length, num_features)。
                              (32, 12, 27)。

        Returns:
            torch.Tensor: 模型的输出，维度为 (batch_size, output_size)。
        """
        # TCN库期望的输入维度是 (batch_size, num_features, sequence_length)，
        # 对输入进行维度重排。
        x = x.permute(0, 2, 1)

        # 数据通过TCN网络
        y1 = self.tcn(x)

        # y1的输出维度是 (batch_size, num_output_channels, sequence_length)
        last_time_step_output = y1[:, :, -1]

        # 将最后一个时间点的输出喂给线性层，得到最终预测
        o = self.linear(last_time_step_output)

        return o


if __name__ == '__main__':
    print("构建TCN模型架构演示...")

    # --- 1. 定义模型超参数 ---
    INPUT_CHANNELS = 27  # 特征数量，与 X_asset.shape[2] 一致
    OUTPUT_SIZE = 1  # 预测目标数量
    # 定义TCN网络结构：4层，每层的通道数（卷积核数）分别为 32, 64, 64, 32
    NUM_CHANNELS = [32] * 4
    KERNEL_SIZE = 3  # 卷积核大小
    DROPOUT = 0.2  # Dropout比率

    # --- 2. 实例化模型 ---
    model = MyTCNModel(
        input_size=INPUT_CHANNELS,
        output_size=OUTPUT_SIZE,
        num_channels=NUM_CHANNELS,
        kernel_size=KERNEL_SIZE,
        dropout=DROPOUT
    )

    print("\n模型结构:")
    print(model)

    # --- 3. 创建一个虚拟输入数据并测试模型 ---
    # 假设 batch_size=32, sequence_length=12 (个月)
    dummy_input = torch.randn(32, 12, INPUT_CHANNELS)

    print(f"\n输入数据的维度: {dummy_input.shape}")

    # 进行一次前向传播
    output = model(dummy_input)

    print(f"模型输出的维度: {output.shape}")
    print("演示完成。输出维度 (32, 1) 符合预期！")