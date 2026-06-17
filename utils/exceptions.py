class OCRError(Exception):
    """OCR 识别失败"""
    pass


class ModelAPIError(Exception):
    """大模型 API 调用失败"""
    pass


class MathVerifyError(Exception):
    """数学验算失败"""
    pass


class AgentCommunicationError(Exception):
    """Agent 间通信失败"""
    pass
