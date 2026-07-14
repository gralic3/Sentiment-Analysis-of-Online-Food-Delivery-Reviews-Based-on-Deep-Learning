"""
推理脚本：单条外卖评论情感预测
"""
import argparse
import os
import torch

import config
from model import build_model
from dataset import tokenize, encode, load_data


def load_trained_model(model_name='textcnn', vocab_size=None, device=None):
    device = device or config.DEVICE
    model_path = os.path.join(config.MODEL_DIR, f'{model_name}.pth')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f'模型文件不存在: {model_path}，请先运行 main.py 训练')

    model = build_model(model_name, vocab_size)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict(text: str, model, vocab, device=None) -> dict:
    device = device or config.DEVICE
    tokens = tokenize(text)
    ids = encode(tokens, vocab, config.MAX_SEQ_LEN)
    x = torch.tensor([ids], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = int(probs.argmax())

    label_map = {1: '正向（满意）', 0: '负向（不满）'}
    return {
        'text': text,
        'tokens': tokens,
        'label': label_map[pred],
        'label_id': pred,
        'prob_negative': round(float(probs[0]) * 100, 2),
        'prob_positive': round(float(probs[1]) * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description='外卖评论情感分析推理')
    parser.add_argument('--model', type=str, default='textcnn',
                        help='模型名称: textcnn/bilstm/textcnn_bilstm')
    parser.add_argument('--text', type=str, default=None, help='单条评论文本')
    parser.add_argument('--interactive', action='store_true',
                        help='进入交互式预测模式')
    args = parser.parse_args()

    print('[INFO] 加载词表...')
    _, _, _, vocab = load_data()

    print(f'[INFO] 加载模型: {args.model}')
    model = load_trained_model(args.model, vocab_size=len(vocab))

    if args.interactive:
        print('\n' + '=' * 60)
        print(' 外卖评论情感分析系统 - 交互模式')
        print(' 输入 "q" 退出')
        print('=' * 60)
        while True:
            text = input('\n请输入外卖评论: ').strip()
            if text.lower() == 'q':
                break
            if not text:
                continue
            result = predict(text, model, vocab)
            print(f'  分词: {" / ".join(result["tokens"])}')
            print(f'  预测: 【{result["label"]}】')
            print(f'  置信度: 正向 {result["prob_positive"]}% | '
                  f'负向 {result["prob_negative"]}%')
    elif args.text:
        result = predict(args.text, model, vocab)
        print(f'\n评论: {result["text"]}')
        print(f'分词: {" / ".join(result["tokens"])}')
        print(f'预测: 【{result["label"]}】')
        print(f'置信度: 正向 {result["prob_positive"]}% | '
              f'负向 {result["prob_negative"]}%')
    else:
        demo_texts = [
            "外卖小哥送得很快，炸鸡酥脆可口，味道超棒，下次还会回购。",
            "送餐等了将近两个小时，菜都凉透了，联系客服也无人处理，差评。",
            "黄焖鸡分量足，鸡肉软烂入味，配菜土豆胡萝卜很新鲜，五星好评。",
            "麻辣烫分量极少，价格还贵，食材不新鲜，明显是剩菜。",
        ]
        print('\n' + '=' * 60)
        print(' 外卖评论情感分析演示')
        print('=' * 60)
        for t in demo_texts:
            r = predict(t, model, vocab)
            print(f'\n评论: {r["text"]}')
            print(f'  → 预测: 【{r["label"]}】  '
                  f'(正:{r["prob_positive"]}% / 负:{r["prob_negative"]}%)')


if __name__ == '__main__':
    main()
