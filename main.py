import json
from re import L

# 创建一个json示例

d = {
    "name":"周杰伦",
    "age":12,
    "gender":"男"
}

s = json.dumps(d,ensure_ascii=False)
L = [{
    "name":"周杰伦",
    "age":12,
    "gender":"男"
},
{
    "name":"蔡依林",
    "age":32,
    "gender":"女"
},{
    "name":"小明",
    "age":122,
    "gender":"男"
}
]

s = json.dumps(L,ensure_ascii=False)
print(s,type(s))

res_list = json.loads(s)
print(res_list,type(res_list))