'use strict';
const el = id => document.getElementById(id);
const fmt = (x,k=1) => x.toFixed(k).replace('.',',');
const pct = x => fmt(x*100)+'%';
const names = {single:'Этап обследования · первые 20 с',reference:'Сходство с группой · первые 20 с',spectrum:'Только ЭЭГ',spectrum_duration:'ЭЭГ и время решения',first:'ЭЭГ первой таблицы',pair_eeg:'Только ЭЭГ',pair_time:'Только время решения',pair_both:'ЭЭГ и время решения'};
const hints = {
  single:'Выберите одну из пяти таблиц. Модель сравнит первые 20 секунд ЭЭГ с записями до и после лечения. Длительность решения не участвует в прогнозе.',
  reference:'Выберите одно задание. Модель сравнит первые 20 секунд с группами из отдельной разметки. Оценка не заменяет клиническое заключение.',
  visit:'Выберите 3–5 разных таблиц одного визита. Не включайте запись покоя.',
  pair:'Загрузите по 3–5 таблиц двух визитов одного человека. Имена 1–5 нужны для сопоставления заданий. Порядок загрузки не важен.',
  first:'Выберите запись решения первой таблицы. Для неё обучена отдельная модель.',
  qc:'Выберите один EDF, включая запись покоя. Здесь можно проверить каналы без классификации.'
};
let mode='visit', result=null;
function reset(){
  result=null;
  el('inputs').reset();
  el('output').hidden=true;
  el('status').textContent='';
  for(const id of ['quality','decision','phase','extra','chain','record','channel','summary','intro-result','seconds'])el(id).replaceChildren();
  el('heat').width=1;
}
function choose(next){
  reset(); mode=next;
  document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));
  el('guide').textContent=hints[mode];
  el('label-b').hidden=mode!=='pair';
  el('b').required=mode==='pair';
  el('a').multiple=['pair','visit'].includes(mode);
  el('caption').textContent=mode==='pair'?'Визит A':(el('a').multiple?'Записи визита':'Одна запись');
}
function explain(p){
  const pair=mode==='pair';
  const labels=mode==='reference'?['Контроль','Случай']:pair?['A позже','B позже']:['До','После'];
  const list=p.contributions.filter(c=>Math.abs(c.value)>1e-8).slice(0,3).map(c=>
    '<li>'+c.name+' сдвигает оценку в сторону «'+labels[Number(c.value>0)]+'» ('+(c.value>0?'+':'')+fmt(c.value,3)+').</li>').join('');
  return '<details><summary>Как получен ответ · '+names[p.key]+'</summary><p>Самые большие вклады в линейную оценку</p><ul>'+list+
    '</ul><p class="fine">Итог с учётом всех признаков и свободного члена равен '+fmt(p.logit,3)+'. Положительный знак соответствует «'+labels[1]+'». Вклады показывают работу модели и не объясняют причины состояния человека.</p></details>';
}
function show(){
  el('output').hidden=false;
  el('intro-result').innerHTML=result.demo?'<p class="notice">Демонстрация на искусственном сигнале. Участники исследования здесь не представлены.</p>':'';
  if(result.heldout)el('intro-result').innerHTML='<p class="notice">Запись из исследования. Для прогноза выбрана модель, при обучении которой исключены все записи этого участника.</p>';
  const skipped=result.records.filter(r=>r.error);
  if(skipped.length)el('intro-result').insertAdjacentHTML('beforeend','<p class="notice">Исключено записей — '+skipped.length+' из '+result.records.length+'. Причины доступны в разделе «Качество сигнала».</p>');
  const cards=result.predictions.map(p=>{
    const v=p.validation, ci=v.accuracy_ci||v.ci;
    return '<div class="card"><b>'+names[p.key]+'</b><strong>'+p.label+'</strong><p>Участников в проверке — '+v.n+'. '+(mode==='reference'?'Сбалансированная точность':mode==='single'?'Точность с равным весом визитов':'Верных ответов')+' — '+pct(v.accuracy)+'. 95%-й интервал от '+pct(ci[0])+' до '+pct(ci[1])+'.</p></div>';
  }).join('');
  el('decision').hidden=!cards&&!result.message;
  el('decision').innerHTML=cards?'<h2>Оценка модели</h2><div class="cards">'+cards+'</div><p>Для случайного выбора ориентир — 50%. Проценты показывают точность на группе, а уверенность в конкретном ответе неизвестна.</p>'+result.predictions.map(explain).join(''):'';
  if(result.message)el('decision').textContent=result.message;
  if(cards&&mode==='reference') {
    const v=result.predictions[0].validation;
    el('decision').insertAdjacentHTML('beforeend','<p>Чувствительность — '+pct(v.sensitivity)+'. Специфичность — '+pct(v.specificity)+'. Предсказывается группа из независимой разметки. Для диагностики метод не проверен.</p>');
  } else if(cards&&mode!=='pair'){
    el('decision').insertAdjacentHTML('beforeend','<p class="notice">Клинический статус неизвестен. Модель различает этапы обследования, включая повторные визиты с сохраняющимися симптомами.</p>');
  }
  extended();
  el('record').replaceChildren(...result.records.map((r,i)=>new Option((mode==='pair'?'Визит '+r.group+' · ':'')+'Запись '+r.number+' · '+r.seconds+' с',i)));
  el('channel').replaceChildren(...result.records[0].qc.map((q,i)=>new Option(q.channel,i)));
  quality();
  el('intro-result').scrollIntoView({block:'start',behavior:'smooth'});
}
function extended(){
  const ext=result.additional, box=el('extra');
  box.hidden=!ext||!Object.keys(ext).length;
  if(box.hidden)return;
  if(ext.message){box.textContent=ext.message;return;}
  const labels=mode==='pair'?['A позже','B позже']:['До','После'];
  const labelsByKey={shape:'Форма спектра и асимметрия',behavior:'Время решения',pauses:'Паузы между заданиями',protocol:'Время и паузы',linear:'ЭЭГ и время',protocol_shape:'ЭЭГ, время и паузы'};
  const e=ext.scores||{}, m=ext.matched;
  const rows=Object.entries(e).map(([k,v])=>'<tr><td>'+labelsByKey[k]+'</td><td>'+(Math.abs(v)<1e-9?'Ничья':labels[Number(v>0)])+'</td><td>'+fmt(v,2)+'</td></tr>').join('');
  const conflict=e.shape!==undefined && e.shape*(e.protocol??e.behavior)<0;
  box.innerHTML='<h2>Что меняют время и паузы</h2>'+
    (m?'<div class="card"><b>Порядок по совпадающим заданиям</b><strong>'+m.label+'</strong><p>Сопоставлено заданий — '+m.tasks+', пауз — '+m.pauses+'. Отношение средних геометрических длительностей A к B равно '+fmt(m.ratio,2)+'. Более быстрый визит условно считается повторным.</p></div>':'')+
    (rows?'<p>Разведочные модели дают отдельные ответы. Положительный балл соответствует «'+labels[1]+'». Балл не является вероятностью.</p><div class="scroll"><table><tr><th>Источник</th><th>Ответ</th><th>Балл</th></tr>'+rows+'</table></div>':'')+
    (conflict?'<p class="notice">Оценки по форме ЭЭГ и по времени расходятся. Вывод об этапе ненадёжен.</p>':'')+
    (rows&&e.pauses===undefined?'<p>Не удалось измерить положительные паузы между соседними заданиями для каждого визита. Модели с паузами пропущены.</p>':'')+
    '<p class="fine">На время могут влиять знакомство с заданием и организация обследования. Более быстрое выполнение не доказывает улучшение здоровья.</p>';
}
function rhythm(r){
  const box=el('phase');
  if(!r.phase.length){box.textContent='Недостаточно чистых блоков. Нужны хотя бы четыре отрезка по 4 секунды на каждом из трёх каналов.';return;}
  const rows=r.phase.map(x=>'<tr><td>'+x.name+'</td><td>'+fmt(x.center,3)+'</td><td>'+fmt((x.left+x.right)/2,3)+'</td><td>'+fmt(x.contrast,3)+'</td></tr>').join('');
  const x=r.phase[0];
  box.innerHTML='<p>При 120 ударах в минуту ожидается ритм 2 Гц. Каждый восьмой удар повторяется раз в 4 секунды, или с частотой 0,25 Гц.</p>'+
    '<div class="scroll"><table><tr><th>Частота</th><th>Фаза PPC</th><th>Соседние</th><th>Разность</th></tr>'+rows+'</table></div>'+
    '<p class="fine">PPC измеряет сходство фаз между неперекрывающимися блоками по 4 с. Для первой строки использовано каналов — '+x.channels+', блоков на канал — от '+x.blocks+'. Значения около нуля соответствуют слабой согласованности, близкие к единице — высокой. Сравнение идёт с частотами на 0,125 Гц выше и ниже. Огибающая рассчитана по мощности в полосе 8–30 Гц.</p>'+
    '<p>Здесь нет привязки к отдельным звуковым меткам. Одна таблица не подтверждает связь ритма со звуком или с диагнозом.</p>';
}
function quality(){
  const r=result.records[+el('record').value];
  el('summary').textContent=r.error||('Пригодно каналов — '+r.qc.filter(q=>q.used).length+' из 6. Длительность записи — '+r.seconds+' с.');
  el('quality').innerHTML=r.qc.map((q,i)=>{
    const reasons=Object.entries(q.reasons).map(([k,v])=>k+' · '+v+' с').join(', ');
    const bars=r.valid[i].map(good=>'<span class="'+(!q.used?'off':good?'':'bad')+'"></span>').join('');
    return '<div class="item"><b>'+q.channel+'</b><div class="track">'+bars+'</div><span>'+(q.used?(q.bad?q.bad+' с помех':'без помех'):'исключён')+'</span>'+(reasons?'<small>'+reasons+'</small>':'')+'</div>';
  }).join('');
  const states=['β','≈','α'];
  el('chain').innerHTML=r.error?'<p>Недостаточно данных.</p>':'<p>В строках текущее состояние, в столбцах следующее. Сравнивается средняя спектральная плотность в α- и β-диапазонах. Границы состояний — −3 и +3 дБ. Добавлено по 0,5 к каждому числу переходов, поэтому при отсутствии наблюдений строка равномерна.</p><table><tr><th>Из / в</th><th>β</th><th>≈</th><th>α</th></tr>'+
    states.map(a=>'<tr><th>'+a+'</th>'+states.map(b=>'<td>'+pct(r.features[a+' → '+b])+'</td>').join('')+'</tr>').join('')+'</table>';
  rhythm(r);
  draw();
}
function draw(){
  const r=result.records[+el('record').value],i=+el('channel').value;
  const canvas=el('heat'),ctx=canvas.getContext('2d');
  canvas.width=r.seconds;canvas.height=39;el('seconds').textContent=r.seconds+' с';
  const colors=[[23,38,62],[19,110,136],[65,185,162],[244,214,113],[250,121,80]];
  r.heat[i].forEach((bins,t)=>bins.forEach((v,f)=>{
    let z=Math.min(3.999,Math.max(0,(v+15)/10)),a=Math.floor(z);
    let rgb=colors[a].map((c,k)=>Math.round(c+(z-a)*(colors[a+1][k]-c)));
    ctx.fillStyle=r.valid[i][t]?'rgb('+rgb.join(',')+')':'#c6cfd1';
    ctx.fillRect(t,38-f,1,1);
  }));
}
async function submit(demo){
  const data=new FormData();
  data.set('mode',mode);
  if(demo)data.set('demo','1');
  else for(const key of (mode==='pair'?['a','b']:['a'])){
    const files=[...el(key).files];
    if(mode!=='qc'&&files.some(f=>/^покой(\.edf)?$/iu.test(f.name))){
      el('output').hidden=true;el('status').textContent='Для покоя выберите «Только качество».';return;
    }
    for(const f of files){
      const number=/^([1-5])(?:\.edf)?$/i.exec(f.name)?.[1]||'';
      if(mode==='first'&&number&&number!=='1'){el('status').textContent='Для этой записи выберите «Одна ЭЭГ».';return;}
      data.append(key,f,'signal.edf');
      data.append(key+'_number',number);
    }
  }
  el('output').hidden=true;
  el('status').textContent='Обработка записей…';
  document.querySelectorAll('button,input').forEach(b=>b.disabled=true);
  try{
    const reply=await fetch('/analyze',{method:'POST',headers:{'X-EEG-Lab':'local'},body:data});
    result=await reply.json();
    if(!reply.ok)throw Error(result.error||'Не удалось обработать запись.');
    el('status').textContent='';show();
  }catch(e){el('status').textContent=e.message;}
  finally{document.querySelectorAll('button,input').forEach(b=>b.disabled=false);}
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>choose(b.dataset.mode));
el('inputs').onsubmit=e=>{e.preventDefault();submit(false);};
el('demo').onclick=()=>submit(true);
el('clear').onclick=reset;
el('inputs').onchange=()=>{el('output').hidden=true;el('status').textContent='';};
el('record').onchange=quality;
el('channel').onchange=draw;
el('print').onclick=()=>window.print();
el('save').onclick=()=>{
  const data={...result,records:result.records.map(({seconds,number,group,qc,error,phase})=>({seconds,number,group,qc,error,phase}))};
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  link.download='eeg-summary.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
choose(document.querySelector('main').dataset.short==='1'?'single':'visit');
