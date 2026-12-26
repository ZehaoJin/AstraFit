"use strict";
/* Small expression grammar for presentation and source generation.
   No evaluation, Python runtime, data access or requests. */
const reserved = new Set(("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield").split(" "));
const funcs = new Set("ln log log10 exp sqrt abs Abs sin cos tan tanh square cube".split(" "));
const validName = s => /^[A-Za-z][A-Za-z0-9_]*$/.test(s) && !reserved.has(s) && !funcs.has(s);
const numeric = /^(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$/;
function identifier(s) {
  const [base, ...parts] = s.split("_");
  const text = t => t.length===1 ? t : "\\mathrm{"+t.replaceAll("_","\\_")+"}";
  const atom = t => /^\d+$/.test(t) ? "<mn>"+t+"</mn>" : "<mi"+(t.length===1?"":' mathvariant="normal"')+">"+t+"</mi>";
  if(!parts.length) return {tex:text(base),html:atom(base)};
  const sub = parts.join("_");
  return {tex:text(base)+"_{"+text(sub)+"}",html:"<msub>"+atom(base)+atom(sub)+"</msub>"};
}
function formatExpression(raw, target) {
  const error = msg => {throw Error(msg)};
  if(!validName(target)) error("Use a response name such as y or luminosity.");
  if(!raw.trim()) error("Enter the right-hand side or insert a predictor to start.");
  const spans = [...raw.matchAll(/\*\*|[A-Za-z][A-Za-z0-9_]*|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\S/g)];
  const tokens = spans.map(t=>t[0]), powers=[];
  if(tokens.length>512) error("Shorten the equation to 512 tokens or fewer.");
  let pos=0;
  const names = new Set();
  const peek = () => tokens[pos];
  const take = () => tokens[pos++];
  const group = a => ({tex:"\\left("+a.tex+"\\right)",html:"<mrow><mo>(</mo>"+a.html+"<mo>)</mo></mrow>",power:a.power,literal:a.literal});
  const pair = (a,b,tex,op) => ({tex:a.tex+tex+b.tex,html:"<mrow>"+a.html+op+b.html+"</mrow>",power:a.power||b.power});
  function args() {
    let a=sum();
    if(take()!==")") error("Check for a missing closing parenthesis or multiplication sign.");
    return a;
  }
  function primary() {
    const token=take();
    if(!token) error("Complete the expression after the operator.");
    if(token==="(") return group(args());
    if(numeric.test(token)){
      if(!Number.isFinite(Number(token))||/^0\d*[1-9]\d*$/.test(token)) error("Check the numeric literal "+token+".");
      return {tex:token.replace(/[eE]([+\-]?\d+)/,"\\times 10^{$1}"),html:"<mn>"+token+"</mn>",literal:token};
    }
    if(funcs.has(token)) {
      if(take()!=="(") error("Follow "+token+" with an argument in parentheses.");
      const a=args(), g=group(a);
      if(token==="sqrt")return {tex:"\\sqrt{"+a.tex+"}",html:"<msqrt>"+a.html+"</msqrt>",power:a.power};
      if(token.toLowerCase()==="abs")return {tex:"\\left|"+a.tex+"\\right|",html:"<mrow><mo>|</mo>"+a.html+"<mo>|</mo></mrow>",power:a.power};
      if(token==="square"||token==="cube") {
        const n=token==="square"?"2":"3";
        return {tex:g.tex+"^{"+n+"}",html:"<msup>"+g.html+"<mn>"+n+"</mn></msup>",power:a.power};
      }
      const fn=token==="log10"?"log_{10}":token;
      const label=token==="log10"?"<msub><mi>log</mi><mn>10</mn></msub>":"<mi mathvariant='normal'>"+token+"</mi>";
      return {tex:"\\"+fn+g.tex,html:"<mrow>"+label+g.html+"</mrow>",power:a.power};
    }
    if(!validName(token))error("Use names, numbers, parentheses and supported operators. Enter only the right-hand side.");
    if(peek()==="(") error("Unknown function "+token+". For multiplication, insert * before the parenthesis.");
    if(token===target)error("The response cannot appear on the right-hand side.");
    names.add(token);
    return identifier(token);
  }
  function unary(){
    if(peek()==="+"||peek()==="-"){
      const op=take(), a=unary();
      const literal=a.literal===undefined?undefined:(op==="-"?-1:1)*Number(a.literal);
      return {tex:op+a.tex,html:"<mrow><mo>"+(op==="-"?"−":"+")+"</mo>"+a.html+"</mrow>",power:a.power,literal};
    }
    let a=primary();
    if(peek()==="^"||peek()==="**"){
      take();
      const begin=pos,b=unary();
      if(b.power) error("Nested exponents are unsupported.");
      if(b.literal!==undefined){
        const value=Number(b.literal);
        if(Math.abs(value)>100)error("Fixed exponents must lie between −100 and 100.");
        powers.push({start:spans[begin].index,end:spans[pos-1].index+tokens[pos-1].length,value});
      }
      a={tex:"{"+a.tex+"}^{"+b.tex+"}",html:"<msup>"+a.html+b.html+"</msup>",power:true};
    }
    return a;
  }
  function product(){
    let a=unary();
    while(peek()==="*"||peek()==="/"){
      const op=take(),b=unary();
      if(op==="/")a={tex:"\\frac{"+a.tex+"}{"+b.tex+"}",html:"<mfrac>"+a.html+b.html+"</mfrac>",power:a.power||b.power};
      else a=pair(a,b,/^[\d.+-]/.test(b.tex)?"\\cdot ":"\\,",/^[\d.+-]/.test(b.tex)?"<mo>·</mo>":"<mspace width='0.17em'/>");
    }
    return a;
  }
  function sum(){
    let a=product();
    while(peek()==="+"||peek()==="-"){
      const op=take(); a=pair(a,product()," "+op+" ","<mo>"+(op==="-"?"−":"+")+"</mo>");
    }
    return a;
  }
  const rhs=sum(), lhs=identifier(target);
  if(peek())error("Unexpected “"+peek()+"”. Use * for multiplication and check parentheses.");
  return {names:[...names],powers,tex:lhs.tex+" = "+rhs.tex,html:'<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>'+lhs.html+'<mo>=</mo>'+rhs.html+'</mrow></math>'};
}
