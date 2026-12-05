"""데모 데이터(recipes_demo.json) 생성 스크립트

실행: `python build_demo_data.py recipes_raw_v3.csv` → recipes_demo.json

  - CUR: 원본 레시피 ID별 '뺄 재료 → (제외 조건, [(대체 재료, 매칭 단어)])'를 직접 지정한 임시 대체 후보
      (실제 서비스에서는 2단계 모델(재료 기여도/대체) 결과로 교체)
  - 결과 레시피: 대체 재료는 포함하고 뺄 재료는 없는 레시피 중 상위 5개
      - 점수: 재료 이름·재료 핵심어 Jaccard + 레시피명 단어 겹침
      - 실제 서비스에서는 1단계 레시피 유사도 결과로 교체
  - 출력 형태:
      { recipes: { [id]: { name, ingredients[], steps[] } },
        demos:   [ { id, substitutes: { [뺄 재료]: [ { name, results: [ { id, score, match } ] } ] } } ] }
"""
import pandas as pd, ast, re, json, sys, collections
df=pd.read_csv(sys.argv[1])
df['ing']=df.ingredients.apply(lambda s: list(dict.fromkeys(ast.literal_eval(s))))
df['st']=df.steps.apply(ast.literal_eval)
R={int(r.id):r for r in df.itertuples()}
def rx(term): return re.compile(r'(^|\b)'+re.escape(term)+r'(e?s)?\b')
def has(ings, terms): 
    pats=[rx(t) for t in terms]; return any(p.search(i) for i in ings for p in pats)
def exact(ings, terms): return any(i in terms for i in ings)
def stem(w): return re.sub(r'(es|s)$','',w)
def heads(ings): return {stem(i.split()[-1]) for i in ings}
def sim(a,b):
    A,B=set(a),set(b); ja=len(A&B)/len(A|B)
    HA,HB=heads(a),heads(b); jh=len(HA&HB)/len(HA|HB)
    return 0.5*ja+0.5*jh
STOP={'easy','best','perfect','quick','with','style','simple','favorite','family','yummy','homemade','classic','great','kitchen','grandmas'}
def nt(n): return {w for w in n.split() if len(w)>3 and w not in STOP}
# 원본 레시피 ID → {뺄 재료: (제외 단어, [(대체 재료, 매칭 단어)])}
#   - 단어는 단어 경계 기준 부분 일치, '='로 시작하면 재료 이름 전체 일치
CUR={
499931:{  # perfect buttermilk pancakes
 'buttermilk':(['buttermilk'],[('milk',['milk']),('plain yogurt',['yogurt']),('sour cream',['sour cream'])]),
 'butter':(['butter','=unsalted butter'],[('margarine',['margarine']),('vegetable oil',['vegetable oil','canola oil']),('applesauce',['applesauce'])]),
 'sugar':(['=sugar','=white sugar','=granulated sugar'],[('brown sugar',['brown sugar']),('honey',['honey']),('maple syrup',['maple syrup'])]),
 'flour':(['=flour','=all-purpose flour','=plain flour','=white flour'],[('whole wheat flour',['whole wheat flour']),('rolled oats',['rolled oats','oats']),('bisquick baking mix',['bisquick'])]),
 'egg':(['egg'],[('banana',['banana']),('applesauce',['applesauce'])]),
 'vanilla extract':(['vanilla'],[('cinnamon',['cinnamon']),('almond extract',['almond extract']),('lemon zest',['lemon zest','lemon rind'])]),
},
443943:{  # creamy spaghetti
 'spaghetti':(['spaghetti'],[('penne pasta',['penne']),('elbow macaroni',['macaroni']),('egg noodles',['egg noodles']),('fettuccine',['fettuccine'])]),
 'lean ground beef':(['ground beef','beef'],[('ground turkey',['ground turkey']),('italian sausage',['italian sausage']),('ground chicken',['ground chicken']),('mushrooms',['mushroom'])]),
 'spaghetti sauce':(['spaghetti sauce'],[('marinara sauce',['marinara']),('tomato sauce',['tomato sauce']),('alfredo sauce',['alfredo'])]),
 'light cream cheese':(['cream cheese'],[('sour cream',['sour cream']),('ricotta cheese',['ricotta']),('cottage cheese',['cottage cheese']),('heavy cream',['heavy cream','whipping cream'])]),
 'parmesan cheese':(['parmesan'],[('mozzarella cheese',['mozzarella']),('romano cheese',['romano']),('cheddar cheese',['cheddar'])]),
},
141457:{  # benihana fried rice
 'cooked chicken':(['chicken'],[('shrimp',['shrimp']),('ham',['ham']),('tofu',['tofu']),('bacon',['bacon'])]),
 'steamed rice':(['rice'],[('quinoa',['quinoa']),('noodles',['noodle'])]),
 'eggs':(['egg'],[('tofu',['tofu'])]),
 'carrot':(['carrot'],[('peas',['peas']),('corn',['corn']),('bell pepper',['bell pepper'])]),
 'butter':(['butter'],[('sesame oil',['sesame oil']),('margarine',['margarine'])]),
 'soy sauce':(['soy sauce'],[('oyster sauce',['oyster sauce']),('teriyaki sauce',['teriyaki']),('fish sauce',['fish sauce'])]),
 'onion':(['=onion','=onions','=yellow onion','=white onion'],[('shallots',['shallot']),('leek',['leek'])]),
},
112140:{  # all in the kitchen chili
 'ground beef':(['ground beef','beef'],[('ground turkey',['ground turkey']),('italian sausage',['italian sausage','pork sausage']),('chicken',['chicken'])]),
 'kidney beans':(['kidney bean'],[('black beans',['black bean']),('pinto beans',['pinto bean']),('chickpeas',['chickpea','garbanzo'])]),
 'cheddar cheese':(['cheddar'],[('monterey jack cheese',['monterey jack']),('pepper jack cheese',['pepper jack']),('mozzarella cheese',['mozzarella'])]),
 'yellow onions':(['=onion','=onions','=yellow onion','=yellow onions'],[('red onion',['red onion']),('shallots',['shallot'])]),
 'lettuce':(['lettuce'],[('cabbage',['cabbage']),('spinach',['spinach'])]),
},
357609:{  # curried carrot potato soup
 'potatoes':(['potato','=potatoes'],[('sweet potatoes',['sweet potato']),('cauliflower',['cauliflower']),('butternut squash',['butternut squash'])]),
 'vegetable broth':(['vegetable broth','vegetable stock'],[('chicken broth',['chicken broth','chicken stock']),('beef broth',['beef broth','beef stock'])]),
 'curry powder':(['curry powder'],[('ground cumin',['cumin']),('garam masala',['garam masala']),('turmeric',['turmeric'])]),
 'carrots':(['carrot'],[('pumpkin',['pumpkin']),('butternut squash',['butternut squash'])]),
},
263679:{  # joy's chicken salad
 'boneless chicken breast halves':(['chicken'],[('tuna',['tuna']),('turkey',['turkey']),('shrimp',['shrimp']),('hard-boiled eggs',['hard-boiled egg','hard boiled egg'])]),
 'mayonnaise':(['mayonnaise','mayo'],[('greek yogurt',['greek yogurt','plain yogurt']),('sour cream',['sour cream']),('miracle whip',['miracle whip'])]),
 'celery':(['celery'],[('cucumber',['cucumber']),('apple',['apple']),('red bell pepper',['red bell pepper'])]),
 'dill pickles':(['pickle'],[('sweet pickle relish',['relish']),('capers',['caper']),('olives',['olives'])]),
 'dijon mustard':(['dijon'],[('yellow mustard',['prepared mustard','yellow mustard']),('honey mustard',['honey mustard'])]),
},
375810:{  # blueberry muffins
 'fresh blueberries':(['blueberr'],[('raspberries',['raspberr']),('bananas',['banana']),('chocolate chips',['chocolate chip']),('cranberries',['cranberr'])]),
 'milk':(['=milk','=whole milk','=2% milk'],[('buttermilk',['buttermilk']),('plain yogurt',['yogurt']),('sour cream',['sour cream'])]),
 'vegetable oil':(['vegetable oil'],[('applesauce',['applesauce']),('canola oil',['canola oil'])]),
 'white sugar':(['=sugar','=white sugar','=granulated sugar'],[('brown sugar',['brown sugar']),('honey',['honey'])]),
 'ground cinnamon':(['cinnamon'],[('nutmeg',['nutmeg']),('ginger',['ginger'])]),
},
}
# 'blueberr' 같은 어간은 접두어로 매칭 (뒤에 s/es만 붙는 일반 단어와 구분)
def mk(term):
    if term.endswith(('err','ber','pick')) or term in ('blueberr','raspberr','cranberr','caper','pickle','mushroom','shallot','leek','noodle','chickpea','tofu'):
        return re.compile(r'\b'+re.escape(term))
    return re.compile(r'\b'+re.escape(term)+r'(e?s)?\b')
def which(ings, terms):
    for t in terms:
        if t.startswith('='):
            if t[1:] in ings: return t[1:]
        else:
            p=mk(t)
            for i in ings:
                if p.search(i): return i
    return None
def match(ings, terms):
    for t in terms:
        if t.startswith('='):
            if t[1:] in ings: return True
        else:
            p=mk(t)
            if any(p.search(i) for i in ings): return True
    return False
recipes={}; demos=[]
def add(rid):
    r=R[rid]; recipes[str(rid)]={'name':r.name,'ingredients':r.ing,'steps':r.st}
for oid,targets in CUR.items():
    add(oid); o=R[oid]
    assert all(t in o.ing for t in targets), (oid,[t for t in targets if t not in o.ing])
    sub_out={}
    for t,(excl,subs) in targets.items():
        lst=[]
        for label,terms in subs:
            base=[i for i in o.ing if i!=t]+[label]
            sc=[]
            for sid,s in R.items():
                if sid==oid: continue
                if not match(s.ing,terms) or match(s.ing,excl): continue
                v=sim(base,s.ing)+0.08*len(nt(o.name)&nt(s.name))
                sc.append((round(v,3),sid))
            sc.sort(reverse=True); top=[x for x in sc[:5] if x[0]>0.05]
            if len(top)>=2:
                for _,sid in top: add(sid)
                lst.append({'name':label,'results':[{'id':str(sid),'score':v,'match':which(R[sid].ing,terms)} for v,sid in top]})
        sub_out[t]=lst
    demos.append({'id':str(oid),'substitutes':sub_out})
data={'recipes':recipes,'demos':demos}
s=json.dumps(data,ensure_ascii=False,separators=(',',':'))
open('recipes_demo.json','w').write(s)
print(f'{len(recipes)} recipes, {len(s):,} bytes -> recipes_demo.json')
