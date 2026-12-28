// Run with node --test scripts/test_tracker_trio.mjs. No files outside the template are read.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash, webcrypto} from 'node:crypto';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const template = readFileSync(new URL('tracker_trio.html', import.meta.url), 'utf8');
const session = '8a'.repeat(12);
const modes = ['fcpe','swift','sustain'];
const trials = [{item:2, order:modes}, {item:1, order:['swift','sustain','fcpe']}, {item:1, order:null}];
const key = {session, trials};
const encode = data => Buffer.from(JSON.stringify(data, null, 2)+'\n');
const digest = data => createHash('sha256').update(encode(data)).digest('hex');
const copy = data => JSON.parse(JSON.stringify(data));

function fixture(expected=key) {
  const page = template.replaceAll('__SESSION__', session).replaceAll('__COUNT__', String(trials.length))
    .replaceAll('__KEY_HASH__', digest(expected));
  assert.doesNotMatch(page, /__[A-Z_]+__|https?:\/\//);
  const elements = {};
  const inputs = Array.from(page.matchAll(/name="vote" type="radio" value="(.*?)"/g), m => ({value:m[1]}));
  const tag = () => ({
    children: [], append(x) { this.children.push(x); },
    insertRow() { const tr=tag(); this.append(tr); return tr; },
    replaceChildren(...items) { this.children=items; },
    pause() { this.paused=true; }, click() {},
  });
  for (const [,id] of page.matchAll(/\bid="([^"]+)"/g)) {
    assert.ok(!(id in elements));
    elements[id] = {...tag(), id};
  }
  const document = {getElementById:id => elements[id], querySelectorAll:() => inputs, createElement:tag};
  let saved;
  const URL = {createObjectURL(blob) { saved=blob; return 'blob:saved'; }};
  const script = page.split('<script>')[1].split('</script>')[0];
  const api = vm.runInNewContext(script+'\n({score,readKey,readAnswers,complete})',
    {crypto:webcrypto,TextDecoder,document,URL,Blob,setTimeout(){}});
  return {api, e:elements, inputs, saved:async () => JSON.parse(await saved.text())};
}

test('choices cover all strict wins, top ties, all ties and skips', () => {
  const {api,inputs} = fixture();
  const votes = ['A','B','C','AB','AC','BC','tie','skip'];
  assert.deepEqual(inputs.map(i=>i.value), votes);
  for (const order of [modes,['swift','sustain','fcpe'], ['sustain','swift','fcpe']]) {
    const result = api.score(votes.map((_,i)=>({item:i+1,order})), votes);
    assert.equal(result.skipped,1);
    for (const row of result.rows)
      assert.deepEqual([row.left,row.right,row.tied,row.unknown],[2,2,2,2]);
  }
  // AB picks both FCPE and SwiftF0, then C picks FCPE. Control never adds a vote.
  const result = api.score(trials, ['AB','C','tie']);
  assert.deepEqual(copy(result), {
    rows:[{a:0,b:1,left:1,right:0,tied:1,unknown:0},
          {a:0,b:2,left:2,right:0,tied:0,unknown:0},
          {a:1,b:2,left:1,right:0,tied:0,unknown:1}],
    controls:1,same:1,skipped:0,
  });
  assert.equal(api.score(trials,['skip','skip','skip']).skipped,2);
  assert.throws(()=>api.score(trials,['skip',null,'tie']));
});

test('reject modified bytes, mismatched sessions, invalid permutations and answers', async () => {
  const {api} = fixture();
  assert.deepEqual(copy(await api.readKey(encode(key))),trials);
  await assert.rejects(api.readKey(Buffer.from(JSON.stringify(key))));
  const changed = copy(key);
  changed.trials[0].order.reverse();
  await assert.rejects(api.readKey(encode(changed)));
  for (const bad of [{...key,session:'other'}, {...key,trials:trials.slice(1)},
    ...[{item:0,order:null},{item:1,order:['swift','swift','fcpe']},
        {item:1,order:'fcpe'}, {item:1,order:[...modes,'extra']}]
      .map(row=>({session,trials:[row,...trials.slice(1)]}))]) {
    await assert.rejects(fixture(bad).api.readKey(encode(bad)));
  }
  for (const data of [{session:'x',votes:[null,null,null]}, {session,votes:['A']},
                       {session,votes:['A','<b>','tie']},{session,votes:[null,[],null]},key])
    assert.throws(()=>api.readAnswers(data));
});

function ended(audio, ranges=[[0,1]]) {
  audio.duration = 1;
  audio.ended = true;
  audio.played = {length:ranges.length,start:i=>ranges[i][0],end:i=>ranges[i][1]};
  audio.onended();
}

function load(input, obj) {
  const file=encode(obj);
  return input.onchange({target:{files:[{size:file.length,text:async()=>file.toString(),arrayBuffer:async()=>file}]}});
}

test('listen fully, pause other tracks, save and resume, back, finish and verify locally', async () => {
  const start = fixture();
  const first = start.e;
  assert.equal(first.A.src,'1-A.wav');
  first.B.paused = false;
  first.A.onplay();
  assert.ok(first.B.paused);
  assert.ok(first.choices.disabled);
  for (const x of [first.B,first.C]) ended(x);
  ended(first.A, [[0,.1],[.8,1]]);
  assert.ok(first.choices.disabled);
  ended(first.A);
  assert.equal(first.choices.disabled,false);
  first.choices.onchange({target:{value:'AB'}});
  first.next.onclick();
  assert.equal(first.B.src,'2-B.wav');
  assert.ok(first.next.disabled);
  first.save.onclick();
  const saved = await start.saved();
  assert.deepEqual(saved,{session,votes:['AB',null,null]});
  const {e} = fixture();
  await load(e.resume,saved);
  assert.equal(e.C.src,'2-C.wav');
  e.back.onclick();
  assert.equal(e.choices.disabled,false);
  e.next.onclick();
  for (const value of ['C','tie']) {
    for (const x of [e.A,e.B,e.C]) ended(x);
    e.choices.onchange({target:{value}});
    e.next.onclick();
  }
  assert.ok(e.trial.hidden);
  assert.equal(e.finish.hidden,false);
  await load(e.unlock,{session,trials:[]});
  assert.ok(e.error.textContent);
  assert.equal(e.result.children.length,0);
  await load(e.unlock,key);
  assert.ok(e.unlock.disabled);
  assert.equal(e.error.textContent,'');
  assert.deepEqual(e.result.children[0].children[1].children.map(c=>c.textContent),['FCPE / SwiftF0',1,0,1,0]);
  const resumed=fixture().e;
  await load(resumed.resume,{session,votes:['AB','C','tie']});
  assert.ok(resumed.trial.hidden);
  await load(resumed.unlock,key);
  assert.ok(resumed.unlock.disabled);
});
