import streamlit as st
import sys
import os
import time
import cv2
import pandas as pd
from PIL import Image

# Ensure src module can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.core.communication import CommunicationBus
from src.core.knowledge_base import KnowledgeBase
from src.core.scheduler import WorkflowScheduler
from src.agents.resource_agent import ResourceAgent
from src.agents.algorithm_agent import AlgorithmAgent
from src.agents.tuning_agent import TuningAgent
from src.agents.evaluation_agent import EvaluationAgent

st.set_page_config(page_title="多Agent图像算法自动选择与优化系统", layout="wide")

st.title("🧩 多Agent协同：图像算法自动选择与参数优化系统")

# 初始化系统组件
@st.cache_resource
def init_system():
    bus = CommunicationBus()
    kb = KnowledgeBase()
    scheduler = WorkflowScheduler(bus, kb)
    
    scheduler.register_agent(ResourceAgent())
    scheduler.register_agent(AlgorithmAgent())
    scheduler.register_agent(TuningAgent())
    scheduler.register_agent(EvaluationAgent())
    
    return bus, kb, scheduler

bus, kb, scheduler = init_system()

# 侧边栏设置
with st.sidebar:
    st.header("⚙️ 任务配置")
    task_type = st.selectbox("任务类型", ["denoising", "edge_detection"], format_func=lambda x: "图像去噪" if x == "denoising" else "边缘检测")
    
    st.subheader("⚖️ 动态权重分配 (Performance Weights)")
    weight_time = st.slider("处理时间 (Processing Time)", 0.0, 1.0, 0.3)
    weight_acc = st.slider("算法精度 (Accuracy/SSIM)", 0.0, 1.0, 0.5)
    weight_quant = st.slider("输出数量 (Output Quantity/Edges)", 0.0, 1.0, 0.2)
    
    kb.update_weights(weight_time, weight_acc, weight_quant)
    
    st.subheader("🔄 迭代设置")
    scheduler.max_iterations = st.number_input("最大迭代优化次数", 1, 10, 3)

uploaded_file = st.file_uploader("上传测试图像", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Save uploaded file
    os.makedirs("data", exist_ok=True)
    image_path = os.path.join("data", "input_image.png")
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    col1, col2 = st.columns(2)
    with col1:
        st.image(image_path, caption="原始图像", use_container_width=True)
        
    if st.button("🚀 启动多Agent协同优化", type="primary"):
        with st.spinner("系统正在运行中，Agent正在协同工作..."):
            # Execute workflow
            result = scheduler.execute_workflow(task_type=task_type, image_path=image_path)
            
        if result and "metrics" in result:
            st.success("✅ 优化完成！")
            with col2:
                output_img = result["metrics"].get("output_path", "")
                if os.path.exists(output_img):
                    st.image(output_img, caption="优化后图像", use_container_width=True)
            
            st.header("📊 最终优化结果")
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("选择的最佳算法", result["algorithm"])
            col_b.metric("迭代次数", f"{result['iteration']}/{scheduler.max_iterations}")
            col_c.metric("综合得分", f"{result['metrics']['composite_score']:.4f}")
            
            st.subheader("最佳参数配置")
            st.json(result["params"])
            
            st.subheader("单项指标明细")
            st.write(f"- **处理时间得分:** {result['metrics']['processing_time']:.4f} (实际耗时: {result['metrics']['raw_time']:.4f}s)")
            st.write(f"- **算法精度得分:** {result['metrics']['accuracy']:.4f}")
            st.write(f"- **输出数量得分:** {result['metrics']['output_quantity']:.4f}")
            
        else:
            st.error("❌ 优化失败或未达到预期结果。")

st.divider()
st.header("📡 实时监控与Agent通信日志")

if st.button("刷新日志"):
    pass

logs = bus.get_logs()
if logs:
    st.code("\n".join(logs), language="log")
else:
    st.info("暂无通信日志。")

st.header("🧠 当前知识库状态")
st.json(kb._data)
